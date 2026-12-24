import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
sys.path.insert(0, str(ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx"))

from bilge_onnx import BilgeOnnxEmbedder  # noqa: E402
from eval_retrieval_tr import compute_retrieval_metrics, load_beir_tr  # noqa: E402


def build_long_doc_benchmark(
    data_root: Path,
    tokenizer,
    num_docs: int = 60,
    target_tokens: int = 3800,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, float]], dict[str, str]]:
    """Constructs realistic ~3800-token Turkish documents from TQuAD + SQuAD-TR paragraphs.

    Each document embeds one real TQuAD answering paragraph at a controlled position:
      - 'start'  (~10% depth, well inside the 2048 training limit)
      - 'middle' (~62% depth, ~2350 tokens -> past the 2048 training limit)
      - 'end'    (~90% depth, ~3420 tokens -> near the 4096 boundary)
    Filler paragraphs are drawn from distinct SQuAD-TR Wikipedia articles to form realistic
    multi-section long Turkish documents.
    """
    t_cids, t_ctexts, t_qids, t_qtexts, t_qrels = load_beir_tr(data_root / "tquad")
    _, filler_texts, _, _, _ = load_beir_tr(data_root / "squad-tr")

    t_cid_to_text = dict(zip(t_cids, t_ctexts))

    # Pick unique (doc, query) pairs so each long document has a unique TQuAD target passage
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(t_qids))
    selected: list[tuple[str, str, str, str]] = []
    used_cids: set[str] = set()
    for idx in order:
        qid = t_qids[int(idx)]
        qtext = t_qtexts[int(idx)]
        rel_cids = list(t_qrels[qid].keys())
        if not rel_cids:
            continue
        cid = rel_cids[0]
        if cid in used_cids or cid not in t_cid_to_text:
            continue
        used_cids.add(cid)
        selected.append((qid, qtext, cid, t_cid_to_text[cid]))
        if len(selected) >= num_docs:
            break

    # Pre-compute token lengths of filler paragraphs for fast exact-length assembly
    filler_order = rng.permutation(len(filler_texts))
    filler_pool = [filler_texts[int(i)] for i in filler_order]
    filler_lens = [len(tokenizer.encode(txt, add_special_tokens=False)) for txt in filler_pool]
    filler_cursor = 0

    def take_filler_tokens(budget: int) -> list[str]:
        nonlocal filler_cursor
        parts: list[str] = []
        acc = 0
        while acc < budget:
            idx = filler_cursor % len(filler_pool)
            filler_cursor += 1
            parts.append(filler_pool[idx])
            acc += filler_lens[idx]
        return parts

    positions_cycle = ["start", "middle", "end"]
    depth_map = {"start": 0.08, "middle": 0.62, "end": 0.90}

    long_doc_ids: list[str] = []
    long_doc_texts: list[str] = []
    eval_qids: list[str] = []
    eval_qtexts: list[str] = []
    qrels: dict[str, dict[str, float]] = {}
    qid_to_pos: dict[str, str] = {}

    for i, (qid, qtext, cid, target_para) in enumerate(selected):
        pos_label = positions_cycle[i % 3]
        target_len = len(tokenizer.encode(target_para, add_special_tokens=False))
        remaining = max(target_tokens - target_len, 200)
        before_budget = int(remaining * depth_map[pos_label])
        after_budget = remaining - before_budget

        before_parts = take_filler_tokens(before_budget) if before_budget > 0 else []
        after_parts = take_filler_tokens(after_budget) if after_budget > 0 else []
        full_doc = "\n\n".join(before_parts + [target_para] + after_parts)

        doc_id = f"long_{i}_{cid}"
        long_doc_ids.append(doc_id)
        long_doc_texts.append(full_doc)
        eval_qids.append(qid)
        eval_qtexts.append(qtext)
        qrels[qid] = {doc_id: 1.0}
        qid_to_pos[qid] = pos_label

    return long_doc_ids, long_doc_texts, eval_qids, eval_qtexts, qrels, qid_to_pos


def build_length_degradation_docs(
    target_paras: list[str],
    tokenizer,
    filler_pool: list[str],
    filler_lens: list[int],
    target_len: int,
    seed: int = 123,
) -> list[str]:
    """Places each target paragraph at ~75% depth inside a document of `target_len` tokens."""
    rng = np.random.default_rng(seed + target_len)
    cursor = int(rng.integers(0, len(filler_pool)))
    docs: list[str] = []
    for para in target_paras:
        p_len = len(tokenizer.encode(para, add_special_tokens=False))
        if target_len <= p_len + 40:
            docs.append(para)
            continue
        rem = target_len - p_len
        before_b = int(rem * 0.75)
        after_b = rem - before_b
        before_parts: list[str] = []
        acc = 0
        while acc < before_b:
            idx = cursor % len(filler_pool)
            cursor += 1
            before_parts.append(filler_pool[idx])
            acc += filler_lens[idx]
        after_parts: list[str] = []
        acc = 0
        while acc < after_b:
            idx = cursor % len(filler_pool)
            cursor += 1
            after_parts.append(filler_pool[idx])
            acc += filler_lens[idx]
        docs.append("\n\n".join(before_parts + [para] + after_parts))
    return docs


def chunk_text_by_tokens(text: str, tokenizer, chunk_size: int, overlap: int) -> list[str]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= chunk_size:
        return [text]
    step = max(chunk_size - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(ids), step):
        sub_ids = ids[start : start + chunk_size]
        chunks.append(tokenizer.decode(sub_ids, skip_special_tokens=True))
        if start + chunk_size >= len(ids):
            break
    return chunks


def eval_by_position(
    sim_matrix: np.ndarray,
    doc_ids: list[str],
    eval_qids: list[str],
    qrels: dict[str, dict[str, float]],
    qid_to_pos: dict[str, str],
) -> dict:
    overall = compute_retrieval_metrics(sim_matrix, doc_ids, eval_qids, qrels)
    by_pos: dict[str, dict] = {}
    for pos in ("start", "middle", "end"):
        pos_idx = [i for i, qid in enumerate(eval_qids) if qid_to_pos[qid] == pos]
        sub_sim = sim_matrix[pos_idx]
        sub_qids = [eval_qids[i] for i in pos_idx]
        by_pos[pos] = compute_retrieval_metrics(sub_sim, doc_ids, sub_qids, qrels)
    return {"overall": overall, "by_position": by_pos}


def encode_direct_with_max_len(
    model: SentenceTransformer,
    texts: list[str],
    max_seq_len: int,
    batch_size: int,
) -> tuple[np.ndarray, float, float]:
    use_cuda = torch.cuda.is_available()
    orig_max = model.max_seq_length
    model.max_seq_length = max_seq_len
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    embs = model.encode_document(texts, batch_size=batch_size, convert_to_numpy=True).astype(np.float32)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0

    model.max_seq_length = orig_max
    return embs, elapsed_s, peak_vram_mb


def eval_chunking_strategy(
    model: SentenceTransformer,
    tokenizer,
    q_emb: np.ndarray,
    long_doc_texts: list[str],
    doc_ids: list[str],
    eval_qids: list[str],
    qrels: dict[str, dict[str, float]],
    qid_to_pos: dict[str, str],
    chunk_size: int,
    overlap: int,
    batch_size: int,
) -> dict:
    use_cuda = torch.cuda.is_available()
    t0 = time.perf_counter()
    all_chunks: list[str] = []
    doc_slices: list[tuple[int, int]] = []
    for txt in long_doc_texts:
        chunks = chunk_text_by_tokens(txt, tokenizer, chunk_size=chunk_size, overlap=overlap)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        doc_slices.append((start, len(all_chunks)))

    orig_max = model.max_seq_length
    model.max_seq_length = chunk_size + 32
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    chunk_embs = model.encode_document(all_chunks, batch_size=batch_size, convert_to_numpy=True).astype(np.float32)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
    model.max_seq_length = orig_max

    # 1. Mean-pooled chunk vectors per document
    mean_doc_embs = np.zeros((len(long_doc_texts), chunk_embs.shape[1]), dtype=np.float32)
    for di, (s, e) in enumerate(doc_slices):
        v = chunk_embs[s:e].mean(axis=0)
        mean_doc_embs[di] = v / max(float(np.linalg.norm(v)), 1e-9)
    sim_mean = BilgeOnnxEmbedder.cosine_similarity(q_emb, mean_doc_embs)
    res_mean = eval_by_position(sim_mean, doc_ids, eval_qids, qrels, qid_to_pos)

    # 2. Max-Score across chunks per document
    sim_all_chunks = BilgeOnnxEmbedder.cosine_similarity(q_emb, chunk_embs)
    sim_max = np.zeros((q_emb.shape[0], len(long_doc_texts)), dtype=np.float32)
    for di, (s, e) in enumerate(doc_slices):
        sim_max[:, di] = sim_all_chunks[:, s:e].max(axis=1)
    res_max = eval_by_position(sim_max, doc_ids, eval_qids, qrels, qid_to_pos)

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(all_chunks),
        "avg_chunks_per_doc": round(len(all_chunks) / len(long_doc_texts), 2),
        "encode_time_s": round(elapsed_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "mean_pool": res_mean,
        "max_score": res_max,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 6: Long-context (2048+ tokens) degradation and chunking study.")
    parser.add_argument("--base-model", type=Path, default=ROOT_DIR)
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "data" / "trmteb")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument("--num-docs", type=int, default=60)
    parser.add_argument("--target-tokens", type=int, default=3800)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()

    use_cuda = torch.cuda.is_available()
    model_kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}
    print(f"Loading Bilge-embedding-1B on {'CUDA' if use_cuda else 'CPU'}...", flush=True)
    model = SentenceTransformer(
        str(base_model_dir),
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        processor_kwargs={"local_files_only": True},
    )
    tokenizer = model.tokenizer

    # Build 60 realistic ~3800-token Turkish documents with Start / Middle / End target placement
    doc_ids, long_docs, eval_qids, eval_qtexts, qrels, qid_to_pos = build_long_doc_benchmark(
        data_root=data_root,
        tokenizer=tokenizer,
        num_docs=args.num_docs,
        target_tokens=args.target_tokens,
        seed=args.seed,
    )
    doc_tok_lens = [len(tokenizer.encode(d, add_special_tokens=False)) for d in long_docs]
    print(
        f"Built {len(long_docs)} long Turkish docs: min={min(doc_tok_lens)}, "
        f"mean={np.mean(doc_tok_lens):.0f}, max={max(doc_tok_lens)} tokens",
        flush=True,
    )

    q_emb = model.encode_query(eval_qtexts, batch_size=16, convert_to_numpy=True).astype(np.float32)

    # Experiment 6.1: Length Degradation Curve (Direct Encoding at 512, 1024, 2048, 4096 tokens)
    print("\n=== Experiment 6.1: Direct Encoding Length Degradation (target at ~75% depth) ===", flush=True)
    t_cids, t_ctexts, _, _, t_qrels = load_beir_tr(data_root / "tquad")
    t_cid_to_text = dict(zip(t_cids, t_ctexts))
    target_paras = [t_cid_to_text[list(t_qrels[qid].keys())[0]] for qid in eval_qids]
    _, filler_texts, _, _, _ = load_beir_tr(data_root / "squad-tr")
    filler_lens = [len(tokenizer.encode(txt, add_special_tokens=False)) for txt in filler_texts]

    length_curve: list[dict] = []
    for doc_len in (512, 1024, 2048, 4096):
        docs_at_len = build_length_degradation_docs(
            target_paras, tokenizer, filler_texts, filler_lens, target_len=doc_len, seed=args.seed
        )
        bs = 1 if doc_len >= 2048 else 4
        d_emb, dt_s, vram_mb = encode_direct_with_max_len(model, docs_at_len, max_seq_len=doc_len + 64, batch_size=bs)
        sim = BilgeOnnxEmbedder.cosine_similarity(q_emb, d_emb)
        m = compute_retrieval_metrics(sim, doc_ids, eval_qids, qrels)
        row = {
            "target_doc_tokens": doc_len,
            "encode_time_s": round(dt_s, 2),
            "peak_vram_mb": round(vram_mb, 1),
            **m,
        }
        length_curve.append(row)
        print(
            f"  [len={doc_len:4d} tok] nDCG@10={m['ndcg_at_10']:.2f} | MRR@10={m['mrr_at_10']:.2f} "
            f"| R@1={m['recall_at_1']:.2f} | R@10={m['recall_at_10']:.2f} | time={dt_s:.1f}s | vram={vram_mb:.0f}MB",
            flush=True,
        )

    # Experiment 6.2: Strategy Comparison on the ~3800-token corpus (Start / Middle / End breakdown)
    print("\n=== Experiment 6.2: Long-Document Strategies (~3800-token Turkish docs) ===", flush=True)
    strategies: dict[str, dict] = {}

    # A. Truncation @ 2048
    d_trunc, dt_trunc, vram_trunc = encode_direct_with_max_len(model, long_docs, max_seq_len=2048, batch_size=1)
    res_trunc = eval_by_position(BilgeOnnxEmbedder.cosine_similarity(q_emb, d_trunc), doc_ids, eval_qids, qrels, qid_to_pos)
    strategies["trunc_2048"] = {
        "encode_time_s": round(dt_trunc, 2),
        "peak_vram_mb": round(vram_trunc, 1),
        **res_trunc,
    }
    print(
        f"  [trunc_2048    ] overall nDCG@10={res_trunc['overall']['ndcg_at_10']:.2f} "
        f"(start={res_trunc['by_position']['start']['ndcg_at_10']:.2f}, "
        f"mid={res_trunc['by_position']['middle']['ndcg_at_10']:.2f}, "
        f"end={res_trunc['by_position']['end']['ndcg_at_10']:.2f}) | {dt_trunc:.1f}s | {vram_trunc:.0f}MB",
        flush=True,
    )

    # B. Direct Long Context @ 4096
    d_4096, dt_4096, vram_4096 = encode_direct_with_max_len(model, long_docs, max_seq_len=4096, batch_size=1)
    res_4096 = eval_by_position(BilgeOnnxEmbedder.cosine_similarity(q_emb, d_4096), doc_ids, eval_qids, qrels, qid_to_pos)
    strategies["direct_4096"] = {
        "encode_time_s": round(dt_4096, 2),
        "peak_vram_mb": round(vram_4096, 1),
        **res_4096,
    }
    print(
        f"  [direct_4096   ] overall nDCG@10={res_4096['overall']['ndcg_at_10']:.2f} "
        f"(start={res_4096['by_position']['start']['ndcg_at_10']:.2f}, "
        f"mid={res_4096['by_position']['middle']['ndcg_at_10']:.2f}, "
        f"end={res_4096['by_position']['end']['ndcg_at_10']:.2f}) | {dt_4096:.1f}s | {vram_4096:.0f}MB",
        flush=True,
    )

    # C & D. Chunking 512 (overlap 64) and 1024 (overlap 128) -> both Mean-Pool and Max-Score
    for c_size, ov in ((512, 64), (1024, 128)):
        ch_res = eval_chunking_strategy(
            model=model,
            tokenizer=tokenizer,
            q_emb=q_emb,
            long_doc_texts=long_docs,
            doc_ids=doc_ids,
            eval_qids=eval_qids,
            qrels=qrels,
            qid_to_pos=qid_to_pos,
            chunk_size=c_size,
            overlap=ov,
            batch_size=8 if c_size == 512 else 4,
        )
        strategies[f"chunk_{c_size}_ov{ov}"] = ch_res
        mp = ch_res["mean_pool"]
        ms = ch_res["max_score"]
        print(
            f"  [chunk{c_size}_mean] overall nDCG@10={mp['overall']['ndcg_at_10']:.2f} "
            f"(start={mp['by_position']['start']['ndcg_at_10']:.2f}, "
            f"mid={mp['by_position']['middle']['ndcg_at_10']:.2f}, "
            f"end={mp['by_position']['end']['ndcg_at_10']:.2f}) | {ch_res['encode_time_s']:.1f}s | {ch_res['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        print(
            f"  [chunk{c_size}_max ] overall nDCG@10={ms['overall']['ndcg_at_10']:.2f} "
            f"(start={ms['by_position']['start']['ndcg_at_10']:.2f}, "
            f"mid={ms['by_position']['middle']['ndcg_at_10']:.2f}, "
            f"end={ms['by_position']['end']['ndcg_at_10']:.2f}) | avg_chunks={ch_res['avg_chunks_per_doc']}",
            flush=True,
        )

    del model
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    out_path = output_dir / "benchmarks" / "long_context_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_docs": len(long_docs),
        "doc_token_stats": {
            "min": int(min(doc_tok_lens)),
            "mean": round(float(np.mean(doc_tok_lens)), 1),
            "max": int(max(doc_tok_lens)),
        },
        "seed": args.seed,
        "length_degradation_curve": length_curve,
        "strategies_3800_tokens": strategies,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Step 6 long-context results to {out_path}")


if __name__ == "__main__":
    main()
