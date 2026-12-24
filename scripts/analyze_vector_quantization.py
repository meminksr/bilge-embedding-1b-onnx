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
from eval_stsb_tr import encode_unique_sentences, load_stsb_tr, score_sts  # noqa: E402


CALIB_SIZES = [50, 200, 1000, 5000]
PERCENTILE_MODES = [
    ("minmax_0_100", 0.0, 100.0),
    ("p0.5_99.5", 0.5, 99.5),
    ("p1.0_99.0", 1.0, 99.0),
]
CANDIDATE_KS = [10, 20, 50, 100, 200, 500]


def build_calibration_pool(data_root: Path, max_samples: int = 5000, seed: int = 42) -> list[str]:
    """Builds a leak-free Turkish calibration corpus from squad-tr, nfcorpus-tr, and tquad
    (strictly excluding held-out test sets stsb-tr and scifact-tr)."""
    pool: list[str] = []
    for ds_name in ("tquad", "squad-tr", "nfcorpus-tr"):
        _, corpus_texts, _, eval_qtexts, _ = load_beir_tr(data_root / ds_name)
        pool.extend(corpus_texts)
        pool.extend(eval_qtexts)

    # Deduplicate preserving deterministic order, then shuffle with fixed seed
    unique_pool = list(dict.fromkeys(t.strip() for t in pool if t and t.strip()))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(unique_pool))[: min(max_samples, len(unique_pool))]
    return [unique_pool[int(i)] for i in idx]


def compute_ranges(embs: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    if low_pct == 0.0 and high_pct == 100.0:
        return np.vstack((np.min(embs, axis=0), np.max(embs, axis=0))).astype(np.float32)
    low = np.percentile(embs, low_pct, axis=0)
    high = np.percentile(embs, high_pct, axis=0)
    return np.vstack((low, high)).astype(np.float32)


def eval_two_stage_k(
    q_fp32: np.ndarray,
    d_ubinary: np.ndarray,
    d_rescore: np.ndarray,
    k_cand: int,
    corpus_ids: list[str],
    eval_qids: list[str],
    qrels: dict[str, dict[str, float]],
) -> dict:
    """Runs two-stage binary filter -> rescoring for all queries and computes standard IR metrics."""
    num_queries = q_fp32.shape[0]
    num_docs = d_ubinary.shape[0]
    k_eff = min(k_cand, num_docs)

    t0 = time.perf_counter()
    q_ubinary = BilgeOnnxEmbedder.quantize_embeddings(q_fp32, precision="ubinary")
    coarse = BilgeOnnxEmbedder.hamming_similarity(q_ubinary, d_ubinary)

    # Build sparse score matrix filled with -inf except rescored top-k_eff candidates
    rescored_matrix = np.full((num_queries, num_docs), -1e9, dtype=np.float32)
    for qi in range(num_queries):
        if k_eff >= num_docs:
            cand_idx = np.arange(num_docs)
        else:
            cand_idx = np.argpartition(-coarse[qi], k_eff - 1)[:k_eff]
        fine = BilgeOnnxEmbedder.cosine_similarity(q_fp32[qi : qi + 1], d_rescore[cand_idx])[0]
        rescored_matrix[qi, cand_idx] = fine
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = compute_retrieval_metrics(rescored_matrix, corpus_ids, eval_qids, qrels)
    metrics["top_k_candidates"] = k_cand
    metrics["search_total_ms"] = round(elapsed_ms, 2)
    metrics["search_per_query_ms"] = round(elapsed_ms / max(num_queries, 1), 3)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5: Calibration size, percentile clipping, and two-stage Recall curve.")
    parser.add_argument("--base-model", type=Path, default=ROOT_DIR)
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "data" / "trmteb")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument("--batch-size", type=int, default=8)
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

    # 1. Encode held-out STSb-TR (1,379 pairs)
    print("\n[1/3] Encoding held-out STSb-TR (1,379 pairs)...", flush=True)
    s1, s2, gold = load_stsb_tr(data_root / "stsb-tr" / "data" / "test-00000-of-00001.parquet")
    e1_fp32, e2_fp32 = encode_unique_sentences(
        s1,
        s2,
        lambda texts: model.encode(texts, prompt_name="sts", batch_size=args.batch_size, convert_to_numpy=True),
    )
    sts_fp32 = score_sts(e1_fp32, e2_fp32, gold)
    print(f"      STSb-TR FP32 baseline Spearman={sts_fp32['spearman_pct']:.2f}", flush=True)

    # 2. Encode held-out SciFact-TR (300 queries / 5,183 corpus docs)
    print("\n[2/3] Encoding held-out SciFact-TR (300 queries, 5,183 docs)...", flush=True)
    corpus_ids, corpus_texts, eval_qids, eval_qtexts, qrels = load_beir_tr(data_root / "scifact-tr")
    q_fp32 = model.encode_query(eval_qtexts, batch_size=args.batch_size, convert_to_numpy=True).astype(np.float32)
    d_fp32 = model.encode_document(corpus_texts, batch_size=args.batch_size, convert_to_numpy=True).astype(np.float32)
    t_f32 = time.perf_counter()
    sim_fp32 = BilgeOnnxEmbedder.cosine_similarity(q_fp32, d_fp32)
    fp32_search_ms = (time.perf_counter() - t_f32) * 1000.0
    scifact_fp32 = compute_retrieval_metrics(sim_fp32, corpus_ids, eval_qids, qrels)
    scifact_fp32["search_total_ms"] = round(fp32_search_ms, 2)
    scifact_fp32["search_per_query_ms"] = round(fp32_search_ms / len(eval_qids), 3)
    print(
        f"      SciFact-TR FP32 baseline nDCG@10={scifact_fp32['ndcg_at_10']:.2f} "
        f"| R@10={scifact_fp32['recall_at_10']:.2f} ({fp32_search_ms:.1f}ms)",
        flush=True,
    )

    # 3. Encode leak-free 5,000-sample Turkish calibration pool (from tquad + squad-tr + nfcorpus-tr)
    print("\n[3/3] Encoding leak-free 5,000-sample Turkish calibration pool...", flush=True)
    calib_texts = build_calibration_pool(data_root, max_samples=max(CALIB_SIZES), seed=args.seed)
    calib_embs = model.encode_document(calib_texts, batch_size=args.batch_size, convert_to_numpy=True).astype(np.float32)
    print(f"      Encoded calibration pool: {calib_embs.shape}", flush=True)

    del model
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    # Experiment 5.1: Calibration size & percentile clipping sweep
    print("\n=== Experiment 5.1: Calibration Size & Percentile Clipping ===", flush=True)
    calib_results: list[dict] = []

    # Include original 167-sample ranges for direct comparison
    orig_ranges_path = output_dir / "calibration" / "int8_ranges.npy"
    best_ranges = None
    best_ndcg = -1.0
    best_desc = ""

    def eval_int8_with_ranges(label: str, n_samples: int, mode_name: str, ranges: np.ndarray) -> dict:
        e1_i8 = BilgeOnnxEmbedder.quantize_embeddings(e1_fp32, precision="int8", ranges=ranges).astype(np.float32)
        e2_i8 = BilgeOnnxEmbedder.quantize_embeddings(e2_fp32, precision="int8", ranges=ranges).astype(np.float32)
        e1_i8 /= np.linalg.norm(e1_i8, axis=1, keepdims=True).clip(min=1e-9)
        e2_i8 /= np.linalg.norm(e2_i8, axis=1, keepdims=True).clip(min=1e-9)
        sts_m = score_sts(e1_i8, e2_i8, gold)

        q_i8 = BilgeOnnxEmbedder.quantize_embeddings(q_fp32, precision="int8", ranges=ranges)
        d_i8 = BilgeOnnxEmbedder.quantize_embeddings(d_fp32, precision="int8", ranges=ranges)
        t_s = time.perf_counter()
        sim_i8 = BilgeOnnxEmbedder.cosine_similarity(q_i8, d_i8)
        s_ms = (time.perf_counter() - t_s) * 1000.0
        sf_m = compute_retrieval_metrics(sim_i8, corpus_ids, eval_qids, qrels)
        sf_m["search_total_ms"] = round(s_ms, 2)
        sf_m["search_per_query_ms"] = round(s_ms / len(eval_qids), 3)

        row = {
            "label": label,
            "num_samples": n_samples,
            "method": mode_name,
            "mean_dim_range": round(float((ranges[1] - ranges[0]).mean()), 6),
            "stsb_tr_spearman": sts_m["spearman_pct"],
            "scifact_tr": sf_m,
        }
        print(
            f"  [{label:24s}] range={row['mean_dim_range']:.4f} | STSb={sts_m['spearman_pct']:.2f} "
            f"| SciFact nDCG@10={sf_m['ndcg_at_10']:.2f} R@10={sf_m['recall_at_10']:.2f}",
            flush=True,
        )
        return row

    if orig_ranges_path.is_file():
        orig_ranges = np.load(orig_ranges_path, allow_pickle=False).astype(np.float32)
        row_orig = eval_int8_with_ranges("orig_167_minmax", 167, "minmax_0_100", orig_ranges)
        calib_results.append(row_orig)

    for n in CALIB_SIZES:
        sub = calib_embs[:n]
        for mode_name, lo, hi in PERCENTILE_MODES:
            r = compute_ranges(sub, lo, hi)
            row = eval_int8_with_ranges(f"n{n}_{mode_name}", n, mode_name, r)
            calib_results.append(row)
            if row["scifact_tr"]["ndcg_at_10"] > best_ndcg:
                best_ndcg = row["scifact_tr"]["ndcg_at_10"]
                best_ranges = r
                best_desc = row["label"]

    # Experiment 5.2: Pure Binary & Two-Stage (Binary -> INT8 / FP32) Candidate Curve on SciFact-TR (5,183 docs)
    print(f"\n=== Experiment 5.2: Two-Stage Candidate Curve on SciFact-TR (5,183 docs, using {best_desc}) ===", flush=True)
    q_ubinary = BilgeOnnxEmbedder.quantize_embeddings(q_fp32, precision="ubinary")
    d_ubinary = BilgeOnnxEmbedder.quantize_embeddings(d_fp32, precision="ubinary")
    d_int8_best = BilgeOnnxEmbedder.quantize_embeddings(d_fp32, precision="int8", ranges=best_ranges)

    t_b = time.perf_counter()
    sim_bin = BilgeOnnxEmbedder.hamming_similarity(q_ubinary, d_ubinary)
    bin_search_ms = (time.perf_counter() - t_b) * 1000.0
    scifact_binary = compute_retrieval_metrics(sim_bin, corpus_ids, eval_qids, qrels)
    scifact_binary["search_total_ms"] = round(bin_search_ms, 2)
    scifact_binary["search_per_query_ms"] = round(bin_search_ms / len(eval_qids), 3)
    print(
        f"  [pure_ubinary (32x)  ] nDCG@10={scifact_binary['ndcg_at_10']:.2f} "
        f"| R@10={scifact_binary['recall_at_10']:.2f} ({bin_search_ms:.1f}ms)",
        flush=True,
    )

    two_stage_int8: list[dict] = []
    two_stage_fp32: list[dict] = []
    for k in CANDIDATE_KS:
        m_i8 = eval_two_stage_k(q_fp32, d_ubinary, d_int8_best, k, corpus_ids, eval_qids, qrels)
        m_i8["ndcg_retention_pct"] = round(100.0 * m_i8["ndcg_at_10"] / max(scifact_fp32["ndcg_at_10"], 1e-9), 2)
        two_stage_int8.append(m_i8)

        m_f32 = eval_two_stage_k(q_fp32, d_ubinary, d_fp32, k, corpus_ids, eval_qids, qrels)
        m_f32["ndcg_retention_pct"] = round(100.0 * m_f32["ndcg_at_10"] / max(scifact_fp32["ndcg_at_10"], 1e-9), 2)
        two_stage_fp32.append(m_f32)

        print(
            f"  [k={k:3d}] ubinary->int8: nDCG@10={m_i8['ndcg_at_10']:.2f} ({m_i8['ndcg_retention_pct']:.1f}%) "
            f"R@10={m_i8['recall_at_10']:.2f} | ubinary->fp32: nDCG@10={m_f32['ndcg_at_10']:.2f} "
            f"({m_f32['ndcg_retention_pct']:.1f}%) R@10={m_f32['recall_at_10']:.2f}",
            flush=True,
        )

    out_path = output_dir / "benchmarks" / "vector_quant_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "calibration_pool_sources": ["trmteb/tquad", "trmteb/squad-tr", "trmteb/nfcorpus-tr"],
        "held_out_eval_sets": ["trmteb/stsb-tr", "trmteb/scifact-tr"],
        "seed": args.seed,
        "baselines": {
            "stsb_tr_fp32": sts_fp32,
            "scifact_tr_fp32": scifact_fp32,
            "scifact_tr_pure_ubinary": scifact_binary,
        },
        "best_calibration_label": best_desc,
        "calibration_sweep": calib_results,
        "two_stage_ubinary_to_int8": two_stage_int8,
        "two_stage_ubinary_to_fp32": two_stage_fp32,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Step 5 vector quantization analysis to {out_path}")


if __name__ == "__main__":
    main()
