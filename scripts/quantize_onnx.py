import argparse
import gc
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic


def total_model_size_mb(onnx_path: Path, data_path: Path) -> float:
    total = onnx_path.stat().st_size if onnx_path.exists() else 0
    if data_path.exists():
        total += data_path.stat().st_size
    return total / (1024 ** 2)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Quantize FP32 ONNX Bilge-embedding-1B to INT8.")
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=default_root / "outputs" / "Bilge-embedding-1B-onnx" / "onnx",
        help="Directory containing model.onnx and model.onnx_data.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    onnx_dir = args.onnx_dir.resolve()
    fp32_path = onnx_dir / "model.onnx"
    fp32_data = onnx_dir / "model.onnx_data"
    int8_path = onnx_dir / "model_int8.onnx"
    int8_data = onnx_dir / "model_int8.onnx_data"
    tmp_dir = onnx_dir / "_tmp_int8"

    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found: {fp32_path}")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_int8_path = tmp_dir / "model_int8.onnx"

    print(f"Running INT8 dynamic weight quantization (QUInt8, MatMul/Gemm) on {fp32_path}...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(tmp_int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        use_external_data_format=True,
    )

    if int8_path.exists():
        int8_path.unlink()
    if int8_data.exists():
        int8_data.unlink()

    print("Consolidating quantized weights into single model_int8.onnx_data file...")
    q_model = onnx.load(str(tmp_int8_path), load_external_data=True)
    onnx.save_model(
        q_model,
        str(int8_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_int8.onnx_data",
        size_threshold=1024,
    )
    del q_model
    gc.collect()
    shutil.rmtree(tmp_dir)

    fp32_mb = total_model_size_mb(fp32_path, fp32_data)
    int8_mb = total_model_size_mb(int8_path, int8_data)
    ratio = fp32_mb / int8_mb if int8_mb > 0 else 0.0
    print(f"FP32 ONNX size: {fp32_mb:.2f} MB")
    print(f"INT8 ONNX size: {int8_mb:.2f} MB ({ratio:.2f}x smaller)")

    print("Verifying INT8 ONNX model inference via ONNX Runtime...")
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    ids = rng.integers(3, 1000, size=(2, 16), dtype=np.int64)
    mask = np.array([[1] * 16, [1] * 10 + [0] * 6], dtype=np.int64)
    sent_emb, _ = sess.run(["sentence_embedding", "last_hidden_state"], {"input_ids": ids, "attention_mask": mask})
    norms = np.linalg.norm(sent_emb, axis=1)
    if sent_emb.shape != (2, 2048):
        raise RuntimeError(f"Unexpected shape: {sent_emb.shape}")
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError(f"Norms not unit length: {norms}")
    print(f"INT8 verification passed: shape={sent_emb.shape}, norms={np.round(norms, 5).tolist()}")
    print(f"ONNX INT8 quantization finished in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
