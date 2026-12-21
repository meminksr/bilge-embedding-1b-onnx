import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_beir_tr(dataset_dir: Path) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, float]]]:
    corpus_tbl = pq.read_table(dataset_dir / "corpus" / "corpus-00000-of-00001.parquet")
    queries_tbl = pq.read_table(dataset_dir / "queries" / "queries-00000-of-00001.parquet")
    qrels_tbl = pq.read_table(dataset_dir / "data" / "test-00000-of-00001.parquet")

    corpus_ids = [str(x) for x in corpus_tbl["_id"].to_pylist()]
    titles = corpus_tbl["title"].to_pylist() if "title" in corpus_tbl.column_names else [""] * len(corpus_ids)
    texts = corpus_tbl["text"].to_pylist()
    corpus_texts = [f"{t} {x}".strip() if t else str(x) for t, x in zip(titles, texts)]

    q_id_list = [str(x) for x in queries_tbl["_id"].to_pylist()]
    q_text_map = {qid: str(txt) for qid, txt in zip(q_id_list, queries_tbl["text"].to_pylist())}

    qrels: dict[str, dict[str, float]] = {}
    for qid, cid, score in zip(
        qrels_tbl["query-id"].to_pylist(),
        qrels_tbl["corpus-id"].to_pylist(),
        qrels_tbl["score"].to_pylist(),
    ):
        qid_s, cid_s, sc = str(qid), str(cid), float(score)
        if sc > 0 and qid_s in q_text_map:
            qrels.setdefault(qid_s, {})[cid_s] = sc

    eval_qids = list(qrels.keys())
    eval_qtexts = [q_text_map[qid] for qid in eval_qids]
    return corpus_ids, corpus_texts, eval_qids, eval_qtexts, qrels


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    corpus_ids: list[str],
    eval_qids: list[str],
    qrels: dict[str, dict[str, float]],
) -> dict:
    num_docs = len(corpus_ids)
    k_max = min(100, num_docs)

    ndcg10_list: list[float] = []
    mrr10_list: list[float] = []
    recall1_list: list[float] = []
    recall10_list: list[float] = []
    recall100_list: list[float] = []

    for qi, qid in enumerate(eval_qids):
        scores = sim_matrix[qi]
        if k_max < num_docs:
            top_idx = np.argpartition(-scores, k_max - 1)[:k_max]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        else:
            top_idx = np.argsort(-scores)

        rel_map = qrels[qid]
        total_rel = len(rel_map)
        if total_rel == 0:
            continue

        top_doc_ids = [corpus_ids[idx] for idx in top_idx]

        # nDCG@10
        dcg10 = 0.0
        for rank, did in enumerate(top_doc_ids[:10]):
            rel = rel_map.get(did, 0.0)
            if rel > 0:
                dcg10 += rel / math.log2(rank + 2)
        ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
        idcg10 = sum(r / math.log2(rank + 2) for rank, r in enumerate(ideal_rels))
        ndcg10_list.append(dcg10 / idcg10 if idcg10 > 0 else 0.0)

        # MRR@10
        rr = 0.0
        for rank, did in enumerate(top_doc_ids[:10]):
            if rel_map.get(did, 0.0) > 0:
                rr = 1.0 / (rank + 1)
                break
        mrr10_list.append(rr)

        # Recall@1, @10, @100
        recall1_list.append(sum(1 for did in top_doc_ids[:1] if did in rel_map) / total_rel)
        recall10_list.append(sum(1 for did in top_doc_ids[:10] if did in rel_map) / total_rel)
        recall100_list.append(sum(1 for did in top_doc_ids[: min(100, num_docs)] if did in rel_map) / total_rel)

    return {
        "ndcg_at_10": round(float(np.mean(ndcg10_list)) * 100.0, 2),
        "mrr_at_10": round(float(np.mean(mrr10_list)) * 100.0, 2),
        "recall_at_1": round(float(np.mean(recall1_list)) * 100.0, 2),
        "recall_at_10": round(float(np.mean(recall10_list)) * 100.0, 2),
        "recall_at_100": round(float(np.mean(recall100_list)) * 100.0, 2),
    }


def eval_variant_retrieval(
    variant: str,
    corpus_ids: list[str],
    corpus_texts: list[str],
    eval_qids: list[str],
    eval_qtexts: list[str],
    qrels: dict[str, dict[str, float]],
    base_model_dir: Path,
    output_dir: Path,
    batch_size: int,
    num_threads: int,
) -> dict:
    sys.path.insert(0, str(output_dir))
    from bilge_onnx import BilgeOnnxEmbedder

    t0 = time.perf_counter()
    if variant == "pytorch_bf16_gpu":
        import torch
        from sentence_transformers import SentenceTransformer

        use_cuda = torch.cuda.is_available()
        model_kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}
        model = SentenceTransformer(
            str(base_model_dir),
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            processor_kwargs={"local_files_only": True},
        )
        q_emb = model.encode_query(eval_qtexts, batch_size=batch_size, convert_to_numpy=True).astype(np.float32)
        d_emb = model.encode_document(corpus_texts, batch_size=batch_size, convert_to_numpy=True).astype(np.float32)
        label = "Bilge-1B PyTorch BF16 (GPU)" if use_cuda else "Bilge-1B PyTorch FP32 (CPU)"
        del model
        if use_cuda:
            torch.cuda.empty_cache()
        gc.collect()
    elif variant in ("onnx_fp32", "onnx_int8", "onnx_int8_full", "onnx_int4"):
        import onnxruntime as ort

        model_map = {
            "onnx_fp32": ("Bilge-1B ONNX FP32 (CPU)", "onnx/model.onnx"),
            "onnx_int8": ("Bilge-1B ONNX INT8 (CPU)", "onnx/model_int8.onnx"),
            "onnx_int8_full": ("Bilge-1B ONNX INT8-Full (CPU)", "onnx/model_int8_full.onnx"),
            "onnx_int4": ("Bilge-1B ONNX INT4 (CPU)", "onnx/model_int4.onnx"),
        }
        label, model_file = model_map[variant]
        embedder = BilgeOnnxEmbedder(output_dir, model_file=model_file, providers=["CPUExecutionProvider"])
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        embedder.session = ort.InferenceSession(
            str(embedder.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        q_emb = embedder.encode_query(eval_qtexts, batch_size=batch_size, precision="float32")
        d_emb = embedder.encode_document(corpus_texts, batch_size=batch_size, precision="float32")
        del embedder
        gc.collect()
    else:
        raise ValueError(f"Unknown variant: {variant}")

    elapsed_s = time.perf_counter() - t0
    sim_fp32 = BilgeOnnxEmbedder.cosine_similarity(q_emb, d_emb)
    metrics_fp32 = compute_retrieval_metrics(sim_fp32, corpus_ids, eval_qids, qrels)

    vec_quant: dict = {}
    ranges_path = output_dir / "calibration" / "int8_ranges.npy"
    if ranges_path.is_file():
        ranges = np.load(ranges_path, allow_pickle=False).astype(np.float32)
        q_i8 = BilgeOnnxEmbedder.quantize_embeddings(q_emb, precision="int8", ranges=ranges)
        d_i8 = BilgeOnnxEmbedder.quantize_embeddings(d_emb, precision="int8", ranges=ranges)
        vec_quant["int8"] = compute_retrieval_metrics(
            BilgeOnnxEmbedder.cosine_similarity(q_i8, d_i8),
            corpus_ids,
            eval_qids,
            qrels,
        )

        q_bin = BilgeOnnxEmbedder.quantize_embeddings(q_emb, precision="ubinary")
        d_bin = BilgeOnnxEmbedder.quantize_embeddings(d_emb, precision="ubinary")
        vec_quant["ubinary"] = compute_retrieval_metrics(
            BilgeOnnxEmbedder.hamming_similarity(q_bin, d_bin),
            corpus_ids,
            eval_qids,
            qrels,
        )

    return {
        "variant": variant,
        "label": label,
        "elapsed_s": round(elapsed_s, 2),
        "float32": metrics_fp32,
        "vector_quantization": vec_quant,
    }


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate Bilge-embedding-1B variants on TR-MTEB retrieval datasets.")
    parser.add_argument("--base-model", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, default=default_root / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument("--dataset", type=str, default="tquad", help="Dataset folder name under data/trmteb/")
    parser.add_argument("--data-root", type=Path, default=default_root / "data" / "trmteb")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["pytorch_bf16_gpu", "onnx_fp32", "onnx_int8", "onnx_int8_full", "onnx_int4"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    output_dir = args.output_dir.resolve()
    dataset_dir = (args.data_root / args.dataset).resolve()

    corpus_ids, corpus_texts, eval_qids, eval_qtexts, qrels = load_beir_tr(dataset_dir)
    print(f"Loaded trmteb/{args.dataset}: {len(eval_qids)} queries, {len(corpus_ids)} corpus docs")

    results: list[dict] = []
    for variant in args.variants:
        print(f"\n---> Evaluating [{variant}] on trmteb/{args.dataset}...", flush=True)
        res = eval_variant_retrieval(
            variant=variant,
            corpus_ids=corpus_ids,
            corpus_texts=corpus_texts,
            eval_qids=eval_qids,
            eval_qtexts=eval_qtexts,
            qrels=qrels,
            base_model_dir=base_model_dir,
            output_dir=output_dir,
            batch_size=args.batch_size,
            num_threads=args.threads,
        )
        results.append(res)
        f32 = res["float32"]
        i8 = res["vector_quantization"].get("int8", {})
        ub = res["vector_quantization"].get("ubinary", {})
        print(
            f"     done in {res['elapsed_s']:.1f}s | FP32 nDCG@10={f32['ndcg_at_10']:.2f} "
            f"MRR@10={f32['mrr_at_10']:.2f} R@10={f32['recall_at_10']:.2f} | "
            f"INT8-vec nDCG@10={i8.get('ndcg_at_10', 0):.2f} | Binary-vec nDCG@10={ub.get('ndcg_at_10', 0):.2f}",
            flush=True,
        )

    out_path = output_dir / "benchmarks" / f"retrieval_{args.dataset}_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": f"trmteb/{args.dataset}",
        "split": "test",
        "num_queries": len(eval_qids),
        "num_corpus": len(corpus_ids),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved retrieval results to {out_path}")


if __name__ == "__main__":
    main()
