import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from benchmark_cpu import (  # noqa: E402
    SAMPLE_TURKISH_TEXT,
    SCENARIOS,
    get_cpu_name,
    get_current_rss_mb,
    get_peak_ram_mb,
)


TURKISH_FERTILITY_SENTENCES = [
    "Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.",
    "İş Kanunu uyarınca yıllık ücretli izin süresi, hizmet süresi bir yıldan beş yıla kadar olan çalışanlar için on dört günden az olamaz.",
    "Türkiye Cumhuriyet Merkez Bankası politika faizini enflasyon görünümüne bağlı olarak belirlemektedir.",
    "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.",
    "Vektör veritabanları yüksek boyutlu gömme vektörleri üzerinde hızlı en yakın komşu araması yapmayı sağlar.",
    "Kişisel Verilerin Korunması Kanunu gereğince açık rıza alınmadan özel nitelikli kişisel veriler işlenemez.",
    "ONNX Runtime ile yapılan sekiz bit niceleme, model boyutunu küçültürken işlemci üzerindeki çıkarım hızını artırır.",
    "Borsa İstanbul endeksi bankacılık ve sanayi hisselerindeki alımlarla günü yüzde iki artışla tamamladı.",
]


def dir_weights_size_mb(model_dir: Path) -> float:
    for fname in ("model.safetensors", "pytorch_model.bin"):
        p = model_dir / fname
        if p.is_file():
            return p.stat().st_size / (1024 ** 2)
    return 0.0


def build_exact_token_batch_hf(tokenizer, batch_size: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    repeated = SAMPLE_TURKISH_TEXT * 20
    ids = tokenizer(repeated, add_special_tokens=True, truncation=True, max_length=seq_len)["input_ids"]
    if len(ids) < seq_len:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
        ids = ids + [pad_id] * (seq_len - len(ids))
    input_ids = np.tile(np.array(ids[:seq_len], dtype=np.int64), (batch_size, 1))
    attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
    return input_ids, attention_mask


def run_worker(
    model_key: str,
    models_root: Path,
    num_threads: int,
    warmup: int,
    runs: int,
) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(num_threads)

    model_map = {
        "multilingual-e5-large": ("multilingual-e5-large (PyTorch FP32 CPU)", models_root / "multilingual-e5-large", "mean"),
        "bge-m3": ("BAAI/bge-m3 (PyTorch FP32 CPU)", models_root / "bge-m3", "cls"),
    }
    if model_key not in model_map:
        raise ValueError(f"Unknown model_key: {model_key}")
    label, model_dir, pooling_mode = model_map[model_key]
    disk_mb = dir_weights_size_mb(model_dir)

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    load_s = time.perf_counter() - t_load
    rss_after_load_mb = get_current_rss_mb()

    def forward_fn(ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        ids_t = torch.from_numpy(ids_np)
        mask_t = torch.from_numpy(mask_np)
        with torch.no_grad():
            out = model(input_ids=ids_t, attention_mask=mask_t)
            hidden = out.last_hidden_state
            if pooling_mode == "cls":
                emb = hidden[:, 0]
            else:
                m = mask_t.unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            emb = F.normalize(emb, p=2, dim=1)
        return emb.numpy()

    scenarios_out: dict[str, dict] = {}
    for batch_size, seq_len in SCENARIOS:
        ids_np, mask_np = build_exact_token_batch_hf(tokenizer, batch_size, seq_len)

        for _ in range(warmup):
            _ = forward_fn(ids_np, mask_np)

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out = forward_fn(ids_np, mask_np)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if out.shape != (batch_size, 1024):
                raise RuntimeError(f"Unexpected embedding shape: {out.shape}")
            times_ms.append(dt_ms)

        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        mean = float(np.mean(times_ms))
        std = float(np.std(times_ms))
        sent_per_s = batch_size / (p50 / 1000.0)
        tok_per_s = (batch_size * seq_len) / (p50 / 1000.0)

        scenarios_out[f"b{batch_size}_s{seq_len}"] = {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "mean_ms": round(mean, 2),
            "std_ms": round(std, 2),
            "sentences_per_sec": round(sent_per_s, 2),
            "tokens_per_sec": round(tok_per_s, 1),
        }

    # Measure Turkish tokenization fertility (total tokens on the same 8 Turkish sentences)
    tok_counts = [len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in TURKISH_FERTILITY_SENTENCES]

    return {
        "variant": model_key,
        "label": label,
        "params_m": 560 if model_key == "multilingual-e5-large" else 568,
        "embedding_dim": 1024,
        "disk_size_mb": round(disk_mb, 2),
        "load_time_s": round(load_s, 3),
        "rss_after_load_mb": round(rss_after_load_mb, 1),
        "peak_ram_mb": round(get_peak_ram_mb(), 1),
        "turkish_8sent_total_tokens": int(sum(tok_counts)),
        "scenarios": scenarios_out,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated CPU benchmark for multilingual-e5-large and BGE-M3.")
    parser.add_argument("--models-root", type=Path, default=ROOT_DIR / "data" / "models")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument("--threads", type=int, default=psutil.cpu_count(logical=False) or 4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--worker", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_root = args.models_root.resolve()
    output_dir = args.output_dir.resolve()

    if args.worker:
        res = run_worker(
            model_key=args.worker,
            models_root=models_root,
            num_threads=args.threads,
            warmup=args.warmup,
            runs=args.runs,
        )
        print("__RESULT_JSON__" + json.dumps(res, ensure_ascii=False))
        return

    import torch
    from tokenizers import Tokenizer

    bilge_tok = Tokenizer.from_file(str(output_dir / "tokenizer.json"))
    bilge_8sent_tokens = sum(len(bilge_tok.encode(s, add_special_tokens=False).ids) for s in TURKISH_FERTILITY_SENTENCES)

    metadata = {
        "cpu_name": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads_used": args.threads,
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "bilge_turkish_8sent_total_tokens": int(bilge_8sent_tokens),
    }

    print(f"CPU: {metadata['cpu_name']} ({metadata['physical_cores']}C/{metadata['logical_cores']}T, threads={args.threads})")
    print(f"Bilge-1B Turkish tokenizer on 8 benchmark sentences: {bilge_8sent_tokens} tokens\n")

    results: list[dict] = []
    for key in ("multilingual-e5-large", "bge-m3"):
        print(f"---> Benchmarking [{key}] in isolated CPU process...", flush=True)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--models-root",
            str(models_root),
            "--output-dir",
            str(output_dir),
            "--threads",
            str(args.threads),
            "--warmup",
            str(args.warmup),
            "--runs",
            str(args.runs),
            "--worker",
            key,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker failed for {key} (rc={proc.returncode}):\n{proc.stderr}")

        result_line = next(
            (line for line in proc.stdout.splitlines() if line.startswith("__RESULT_JSON__")),
            None,
        )
        if result_line is None:
            raise RuntimeError(f"Missing result payload for {key}:\n{proc.stdout}\n{proc.stderr}")

        data = json.loads(result_line[len("__RESULT_JSON__") :])
        results.append(data)
        b1_s64 = data["scenarios"]["b1_s64"]
        b8_s256 = data["scenarios"]["b8_s256"]
        print(
            f"     done | load={data['load_time_s']:.2f}s | peak_ram={data['peak_ram_mb']:.0f} MB | "
            f"8sent_tokens={data['turkish_8sent_total_tokens']} | "
            f"b1_s64 p50={b1_s64['p50_ms']:.1f}ms | b8_s256 p50={b8_s256['p50_ms']:.1f}ms ({b8_s256['tokens_per_sec']:.0f} tok/s)",
            flush=True,
        )

    out_path = output_dir / "benchmarks" / "competitors_cpu_performance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "results": results}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved competitor CPU benchmark to {out_path}")


if __name__ == "__main__":
    main()
