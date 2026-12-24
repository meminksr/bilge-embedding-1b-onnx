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

from eval_retrieval_tr import compute_retrieval_metrics, load_beir_tr  # noqa: E402
from eval_stsb_tr import encode_unique_sentences, load_stsb_tr, score_sts  # noqa: E402


RETRIEVAL_DATASETS = ["tquad", "squad-tr", "scifact-tr", "nfcorpus-tr"]


def cosine_sim_batched(q_emb: np.ndarray, d_emb: np.ndarray) -> np.ndarray:
    q = q_emb.astype(np.float32)
    d = d_emb.astype(np.float32)
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-9)
    d = d / np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-9)
    return q @ d.T


def load_model(model_key: str, base_model_dir: Path, models_root: Path) -> tuple[SentenceTransformer, dict]:
    use_cuda = torch.cuda.is_available()
    if model_key == "bilge-1b":
        model_path = base_model_dir
        kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}
        model = SentenceTransformer(
            str(model_path),
            trust_remote_code=True,
            model_kwargs=kwargs,
            processor_kwargs={"local_files_only": True},
        )
        info = {
            "key": "bilge-1b",
            "name": "BILGEM-AI/Bilge-embedding-1B",
            "params_m": 1268,
            "embedding_dim": 2048,
            "dtype": "bfloat16" if use_cuda else "float32",
            "prompt_style": "bilge_instruction",
        }
    elif model_key == "multilingual-e5-large":
        model_path = models_root / "multilingual-e5-large"
        kwargs = {"dtype": torch.float16, "local_files_only": True} if use_cuda else {"local_files_only": True}
        model = SentenceTransformer(
            str(model_path),
            model_kwargs=kwargs,
            processor_kwargs={"local_files_only": True},
        )
        info = {
            "key": "multilingual-e5-large",
            "name": "intfloat/multilingual-e5-large",
            "params_m": 560,
            "embedding_dim": 1024,
            "dtype": "float16" if use_cuda else "float32",
            "prompt_style": "e5_prefix",
        }
    elif model_key == "bge-m3":
        model_path = models_root / "bge-m3"
        kwargs = {"dtype": torch.float16, "local_files_only": True} if use_cuda else {"local_files_only": True}
        model = SentenceTransformer(
            str(model_path),
            model_kwargs=kwargs,
            processor_kwargs={"local_files_only": True},
        )
        info = {
            "key": "bge-m3",
            "name": "BAAI/bge-m3",
            "params_m": 568,
            "embedding_dim": 1024,
            "dtype": "float16" if use_cuda else "float32",
            "prompt_style": "none",
        }
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
    return model, info


def encode_for_task(
    model: SentenceTransformer,
    model_key: str,
    texts: list[str],
    role: str,
    batch_size: int,
) -> np.ndarray:
    """Applies each model's official prompt convention fairly."""
    if model_key == "bilge-1b":
        if role == "sts":
            return model.encode(texts, prompt_name="sts", batch_size=batch_size, convert_to_numpy=True)
        if role == "query":
            return model.encode_query(texts, batch_size=batch_size, convert_to_numpy=True)
        return model.encode_document(texts, batch_size=batch_size, convert_to_numpy=True)

    if model_key == "multilingual-e5-large":
        if role in ("sts", "query"):
            prefixed = [f"query: {t}" for t in texts]
        else:
            prefixed = [f"passage: {t}" for t in texts]
        return model.encode(prefixed, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)

    # bge-m3 uses no task prefix for dense embeddings
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)


def evaluate_model(
    model_key: str,
    base_model_dir: Path,
    models_root: Path,
    data_root: Path,
    batch_size: int,
) -> dict:
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    model, info = load_model(model_key, base_model_dir, models_root)
    load_s = time.perf_counter() - t_load
    print(f"\n=== [{info['name']}] loaded in {load_s:.2f}s (device={model.device}, dtype={info['dtype']}) ===", flush=True)

    # 1. STSb-TR
    s1, s2, gold = load_stsb_tr(data_root / "stsb-tr" / "data" / "test-00000-of-00001.parquet")
    t0 = time.perf_counter()
    e1, e2 = encode_unique_sentences(
        s1,
        s2,
        lambda texts: encode_for_task(model, model_key, texts, role="sts", batch_size=batch_size),
    )
    if use_cuda:
        torch.cuda.synchronize()
    sts_s = time.perf_counter() - t0
    sts_metrics = score_sts(e1, e2, gold)
    sts_metrics["elapsed_s"] = round(sts_s, 2)
    print(f"  [stsb-tr]     Spearman={sts_metrics['spearman_pct']:.2f} | Pearson={sts_metrics['pearson_pct']:.2f} ({sts_s:.1f}s)", flush=True)

    # 2. Retrieval datasets
    retrieval_out: dict[str, dict] = {}
    for ds_name in RETRIEVAL_DATASETS:
        corpus_ids, corpus_texts, eval_qids, eval_qtexts, qrels = load_beir_tr(data_root / ds_name)
        t1 = time.perf_counter()
        q_emb = encode_for_task(model, model_key, eval_qtexts, role="query", batch_size=batch_size)
        d_emb = encode_for_task(model, model_key, corpus_texts, role="document", batch_size=batch_size)
        if use_cuda:
            torch.cuda.synchronize()
        ret_s = time.perf_counter() - t1

        sim = cosine_sim_batched(q_emb, d_emb)
        m = compute_retrieval_metrics(sim, corpus_ids, eval_qids, qrels)
        m["num_queries"] = len(eval_qids)
        m["num_corpus"] = len(corpus_ids)
        m["elapsed_s"] = round(ret_s, 2)
        retrieval_out[ds_name] = m
        print(
            f"  [{ds_name:11s}] nDCG@10={m['ndcg_at_10']:.2f} | MRR@10={m['mrr_at_10']:.2f} "
            f"| R@10={m['recall_at_10']:.2f} | R@100={m['recall_at_100']:.2f} ({ret_s:.1f}s)",
            flush=True,
        )

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
    mean_ndcg10 = round(float(np.mean([v["ndcg_at_10"] for v in retrieval_out.values()])), 2)

    del model
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    return {
        **info,
        "load_time_s": round(load_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "stsb_tr": sts_metrics,
        "retrieval": retrieval_out,
        "retrieval_mean_ndcg_at_10": mean_ndcg10,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Bilge-1B vs multilingual-e5-large vs BGE-M3 on TR-MTEB.")
    parser.add_argument("--base-model", type=Path, default=ROOT_DIR)
    parser.add_argument("--models-root", type=Path, default=ROOT_DIR / "data" / "models")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR / "data" / "trmteb")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bilge-1b", "multilingual-e5-large", "bge-m3"],
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    models_root = args.models_root.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()

    results: list[dict] = []
    for key in args.models:
        results.append(
            evaluate_model(
                model_key=key,
                base_model_dir=base_model_dir,
                models_root=models_root,
                data_root=data_root,
                batch_size=args.batch_size,
            )
        )

    out_path = output_dir / "benchmarks" / "competitors_trmteb_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "datasets": ["trmteb/stsb-tr"] + [f"trmteb/{d}" for d in RETRIEVAL_DATASETS],
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved competitor comparison to {out_path}")


if __name__ == "__main__":
    main()
