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


SCENARIOS = [
    (1, 64),
    (1, 256),
    (1, 512),
    (8, 64),
    (8, 256),
]

SAMPLE_TURKISH_TEXT = (
    "Türkiye Cumhuriyet Merkez Bankası politika faizi kararları, enflasyon görünümü, "
    "ekonomik büyüme verileri ve finansal istikrar hedefleri doğrultusunda değerlendirilir. "
    "Yapay zeka tabanlı Türkçe metin gömme modelleri, hukuk, sağlık, finans ve kamu mevzuatı "
    "gibi alanlarda yüksek doğruluklu anlamsal arama ve belge getirme sistemleri kurulmasını sağlar. "
    "ONNX Runtime ile yapılan sekiz bit ve dört bit ağırlık niceleme yöntemleri, sunucu işlemcilerinde "
    "bellek tüketimini ve yanıt gecikmesini önemli ölçüde azaltarak düşük maliyetli dağıtımı mümkün kılar. "
)


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    return str(name).strip()
        except (ImportError, OSError):
            pass
    return platform.processor() or platform.machine()


def get_peak_ram_mb() -> float:
    mem = psutil.Process(os.getpid()).memory_info()
    peak = getattr(mem, "peak_wset", mem.rss)
    return float(max(peak, mem.rss) / (1024 ** 2))


def get_current_rss_mb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))


def build_exact_token_batch(
    tok: object,
    batch_size: int,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    repeated = SAMPLE_TURKISH_TEXT * 20
    ids = tok.encode(repeated).ids
    if len(ids) < seq_len:
        ids = (ids * ((seq_len // max(len(ids), 1)) + 2))[:seq_len]
    else:
        ids = ids[:seq_len]

    input_ids = np.tile(np.array(ids, dtype=np.int64), (batch_size, 1))
    attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
    return input_ids, attention_mask


def bundle_size_mb(path: Path) -> float:
    if path.suffix == ".safetensors":
        return path.stat().st_size / (1024 ** 2) if path.exists() else 0.0
    total = path.stat().st_size if path.exists() else 0
    data_path = path.with_suffix(".onnx_data")
    if data_path.exists():
        total += data_path.stat().st_size
    return total / (1024 ** 2)


def run_worker(
    variant: str,
    base_model_dir: Path,
    output_dir: Path,
    num_threads: int,
    warmup: int,
    runs: int,
) -> dict:
    tokenizer_path = output_dir / "tokenizer.json"
    scenarios_out: dict[str, dict] = {}

    if variant == "pytorch_fp32_cpu":
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel

        torch.set_num_threads(num_threads)
        disk_mb = bundle_size_mb(base_model_dir / "model.safetensors")

        t_load = time.perf_counter()
        model = AutoModel.from_pretrained(
            str(base_model_dir),
            trust_remote_code=True,
            dtype=torch.float32,
            local_files_only=True,
        )
        model.config.use_cache = False
        model.eval()
        load_s = time.perf_counter() - t_load
        rss_after_load_mb = get_current_rss_mb()

        def forward_fn(ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
            ids_t = torch.from_numpy(ids_np)
            mask_t = torch.from_numpy(mask_np)
            with torch.no_grad():
                out = model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                hidden = out.last_hidden_state
                m = mask_t.unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
                emb = F.normalize(emb, p=2, dim=1)
            return emb.numpy()

        label = "PyTorch FP32 (CPU)"
    else:
        import onnxruntime as ort

        model_map = {
            "onnx_fp32_cpu": ("ONNX FP32 (CPU)", "onnx/model.onnx"),
            "onnx_int8_cpu": ("ONNX INT8 (CPU)", "onnx/model_int8.onnx"),
            "onnx_int8_full_cpu": ("ONNX INT8-Full (CPU)", "onnx/model_int8_full.onnx"),
            "onnx_int4_cpu": ("ONNX INT4 (CPU)", "onnx/model_int4.onnx"),
        }
        label, rel_model = model_map[variant]
        model_path = output_dir / rel_model
        disk_mb = bundle_size_mb(model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        t_load = time.perf_counter()
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        load_s = time.perf_counter() - t_load
        rss_after_load_mb = get_current_rss_mb()

        def forward_fn(ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
            (emb,) = sess.run(
                ["sentence_embedding"],
                {"input_ids": ids_np, "attention_mask": mask_np},
            )
            return emb

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))

    for batch_size, seq_len in SCENARIOS:
        ids_np, mask_np = build_exact_token_batch(tok, batch_size, seq_len)

        for _ in range(warmup):
            _ = forward_fn(ids_np, mask_np)

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out = forward_fn(ids_np, mask_np)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if out.shape != (batch_size, 2048):
                raise RuntimeError(f"Unexpected embedding shape: {out.shape}")
            times_ms.append(dt_ms)

        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        mean = float(np.mean(times_ms))
        std = float(np.std(times_ms))
        sent_per_s = batch_size / (p50 / 1000.0)
        tok_per_s = (batch_size * seq_len) / (p50 / 1000.0)

        key = f"b{batch_size}_s{seq_len}"
        scenarios_out[key] = {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "mean_ms": round(mean, 2),
            "std_ms": round(std, 2),
            "sentences_per_sec": round(sent_per_s, 2),
            "tokens_per_sec": round(tok_per_s, 1),
        }

    return {
        "variant": variant,
        "label": label,
        "disk_size_mb": round(disk_mb, 2),
        "load_time_s": round(load_s, 3),
        "rss_after_load_mb": round(rss_after_load_mb, 1),
        "peak_ram_mb": round(get_peak_ram_mb(), 1),
        "scenarios": scenarios_out,
    }


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Fair isolated CPU benchmark across PyTorch and ONNX variants.")
    parser.add_argument("--base-model", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, default=default_root / "outputs" / "Bilge-embedding-1B-onnx")
    parser.add_argument("--threads", type=int, default=psutil.cpu_count(logical=False) or 4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--worker", type=str, default=None, help="Internal flag: run a single isolated variant.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    output_dir = args.output_dir.resolve()

    if args.worker:
        res = run_worker(
            variant=args.worker,
            base_model_dir=base_model_dir,
            output_dir=output_dir,
            num_threads=args.threads,
            warmup=args.warmup,
            runs=args.runs,
        )
        print("__RESULT_JSON__" + json.dumps(res, ensure_ascii=False))
        return

    import onnxruntime as ort
    import torch

    variants = [
        "pytorch_fp32_cpu",
        "onnx_fp32_cpu",
        "onnx_int8_cpu",
        "onnx_int8_full_cpu",
        "onnx_int4_cpu",
    ]

    metadata = {
        "cpu_name": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "threads_used": args.threads,
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "scenarios": [{"batch_size": b, "seq_len": s} for b, s in SCENARIOS],
    }

    print(f"CPU: {metadata['cpu_name']} ({metadata['physical_cores']}C/{metadata['logical_cores']}T, threads={args.threads})")
    print(f"Running {len(variants)} isolated subprocess benchmarks (warmup={args.warmup}, runs={args.runs})...\n")

    results: list[dict] = []
    for variant in variants:
        print(f"---> Benchmarking [{variant}] in isolated process...", flush=True)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--base-model",
            str(base_model_dir),
            "--output-dir",
            str(output_dir),
            "--threads",
            str(args.threads),
            "--warmup",
            str(args.warmup),
            "--runs",
            str(args.runs),
            "--worker",
            variant,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"[{variant}] FAILED (rc={proc.returncode}):\n{proc.stderr}")
            raise RuntimeError(f"Worker failed for {variant}")

        result_line = next(
            (line for line in proc.stdout.splitlines() if line.startswith("__RESULT_JSON__")),
            None,
        )
        if result_line is None:
            raise RuntimeError(f"Missing result payload for {variant}:\n{proc.stdout}\n{proc.stderr}")

        data = json.loads(result_line[len("__RESULT_JSON__") :])
        results.append(data)
        b1_s64 = data["scenarios"]["b1_s64"]
        b8_s256 = data["scenarios"]["b8_s256"]
        print(
            f"     done | load={data['load_time_s']:.2f}s | peak_ram={data['peak_ram_mb']:.0f} MB | "
            f"b1_s64 p50={b1_s64['p50_ms']:.1f}ms | b8_s256 p50={b8_s256['p50_ms']:.1f}ms ({b8_s256['tokens_per_sec']:.0f} tok/s)",
            flush=True,
        )

    bench_dir = output_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_json = bench_dir / "cpu_performance.json"
    payload = {"metadata": metadata, "results": results}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved fair CPU benchmark to {out_json}")


if __name__ == "__main__":
    main()
