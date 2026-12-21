import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr


def load_stsb_tr(parquet_path: Path) -> tuple[list[str], list[str], np.ndarray]:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"STSb-TR parquet not found: {parquet_path}")
    tbl = pq.read_table(parquet_path)
    s1 = tbl["sentence1"].to_pylist()
    s2 = tbl["sentence2"].to_pylist()
    scores = np.array(tbl["score"].to_pylist(), dtype=np.float32)
    return s1, s2, scores


def encode_unique_sentences(
    s1: list[str],
    s2: list[str],
    encode_fn,
) -> tuple[np.ndarray, np.ndarray]:
    unique_texts = list(dict.fromkeys(s1 + s2))
    idx_map = {t: i for i, t in enumerate(unique_texts)}
    embs = encode_fn(unique_texts).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-9)
    embs = embs / norms
    e1 = embs[[idx_map[t] for t in s1]]
    e2 = embs[[idx_map[t] for t in s2]]
    return e1, e2


def score_sts(e1: np.ndarray, e2: np.ndarray, gold: np.ndarray) -> dict:
    sims = np.sum(e1 * e2, axis=1)
    spear = float(spearmanr(gold, sims).statistic)
    pear = float(pearsonr(gold, sims).statistic)
    return {
        "spearman": round(spear, 6),
        "spearman_pct": round(spear * 100.0, 2),
        "pearson": round(pear, 6),
        "pearson_pct": round(pear * 100.0, 2),
    }


def eval_variant_stsb(
    variant: str,
    s1: list[str],
    s2: list[str],
    gold: np.ndarray,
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
        e1, e2 = encode_unique_sentences(
            s1,
            s2,
            lambda texts: model.encode(texts, prompt_name="sts", batch_size=batch_size, convert_to_numpy=True),
        )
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
        e1, e2 = encode_unique_sentences(
            s1,
            s2,
            lambda texts: embedder.encode(texts, prompt_name="sts", batch_size=batch_size, precision="float32"),
        )
        del embedder
        gc.collect()
    else:
        raise ValueError(f"Unknown variant: {variant}")

    elapsed_s = time.perf_counter() - t0
    metrics = score_sts(e1, e2, gold)

    # Also evaluate calibrated INT8 & Binary vector quantization on the produced embeddings
    ranges_path = output_dir / "calibration" / "int8_ranges.npy"
    vec_quant: dict = {}
    if ranges_path.is_file():
        ranges = np.load(ranges_path, allow_pickle=False).astype(np.float32)
        e1_i8 = BilgeOnnxEmbedder.quantize_embeddings(e1, precision="int8", ranges=ranges).astype(np.float32)
        e2_i8 = BilgeOnnxEmbedder.quantize_embeddings(e2, precision="int8", ranges=ranges).astype(np.float32)
        e1_i8 /= np.linalg.norm(e1_i8, axis=1, keepdims=True).clip(min=1e-9)
        e2_i8 /= np.linalg.norm(e2_i8, axis=1, keepdims=True).clip(min=1e-9)
        vec_quant["int8"] = score_sts(e1_i8, e2_i8, gold)

        e1_bin = BilgeOnnxEmbedder.quantize_embeddings(e1, precision="ubinary")
        e2_bin = BilgeOnnxEmbedder.quantize_embeddings(e2, precision="ubinary")
        # Pairwise Hamming similarity (row-by-row, memory-safe O(N))
        popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
        xor = np.bitwise_xor(e1_bin, e2_bin)
        hamming_sim = 1.0 - (popcount_lut[xor].sum(axis=1).astype(np.float32) / float(e1_bin.shape[1] * 8))
        bin_spear = float(spearmanr(gold, hamming_sim).statistic)
        bin_pear = float(pearsonr(gold, hamming_sim).statistic)
        vec_quant["ubinary"] = {
            "spearman": round(bin_spear, 6),
            "spearman_pct": round(bin_spear * 100.0, 2),
            "pearson": round(bin_pear, 6),
            "pearson_pct": round(bin_pear * 100.0, 2),
        }

    return {
        "variant": variant,
        "label": label,
        "num_pairs": len(s1),
        "elapsed_s": round(elapsed_s, 2),
        "float32": metrics,
        "vector_quantization": vec_quant,
    }


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate Bilge-embedding-1B variants on TR-MTEB STSb-TR.")
    parser.add_argument("--base-model", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, default=default_root / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=default_root / "data" / "trmteb" / "stsb-tr" / "data" / "test-00000-of-00001.parquet",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["pytorch_bf16_gpu", "onnx_fp32", "onnx_int8", "onnx_int8_full", "onnx_int4"],
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    output_dir = args.output_dir.resolve()
    s1, s2, gold = load_stsb_tr(args.parquet.resolve())
    unique_count = len(set(s1 + s2))
    print(f"Loaded trmteb/stsb-tr test split: {len(s1)} pairs ({unique_count} unique sentences)")

    results: list[dict] = []
    for variant in args.variants:
        print(f"\n---> Evaluating [{variant}] on STSb-TR...", flush=True)
        res = eval_variant_stsb(
            variant=variant,
            s1=s1,
            s2=s2,
            gold=gold,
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
            f"     done in {res['elapsed_s']:.1f}s | FP32 Spearman={f32['spearman_pct']:.2f} "
            f"| INT8-vec={i8.get('spearman_pct', 0):.2f} | Binary-vec={ub.get('spearman_pct', 0):.2f}",
            flush=True,
        )

    out_path = output_dir / "benchmarks" / "stsb_tr_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "trmteb/stsb-tr",
        "split": "test",
        "num_pairs": len(s1),
        "unique_sentences": unique_count,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved STSb-TR results to {out_path}")


if __name__ == "__main__":
    main()
