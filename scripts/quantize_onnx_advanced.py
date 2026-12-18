import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnxruntime.quantization import QuantType, matmul_nbits_quantizer, quant_utils, quantize_dynamic


SANITY_QUERIES = [
    "Grip aşısı ne sıklıkla yaptırılmalı?",
    "Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?",
]
SANITY_DOCS = [
    "Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.",
    "Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.",
    "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.",
    "Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir.",
]


def bundle_size_mb(onnx_dir: Path, stem: str) -> float:
    total = 0
    for suffix in (".onnx", ".onnx_data"):
        p = onnx_dir / f"{stem}{suffix}"
        if p.exists():
            total += p.stat().st_size
    return total / (1024 ** 2)


def upgrade_reduce_axes_to_opset18(model: onnx.ModelProto) -> int:
    """Converts opset-17 ReduceMean/ReduceL2 `axes` attributes into opset-18+ tensor inputs."""
    converted = 0
    existing_inits = {init.name for init in model.graph.initializer}
    for idx, node in enumerate(model.graph.node):
        if node.op_type not in ("ReduceMean", "ReduceL2"):
            continue
        axes_attr = next((a for a in node.attribute if a.name == "axes"), None)
        if axes_attr is None:
            continue
        axes_vals = list(axes_attr.ints)
        node.attribute.remove(axes_attr)
        init_name = f"{node.name or node.op_type}_axes_{idx}"
        while init_name in existing_inits:
            init_name += "_x"
        existing_inits.add(init_name)
        axes_tensor = helper.make_tensor(
            name=init_name,
            data_type=TensorProto.INT64,
            dims=[len(axes_vals)],
            vals=axes_vals,
        )
        model.graph.initializer.append(axes_tensor)
        node.input.append(init_name)
        converted += 1
    return converted


def quantize_int8_full(fp32_path: Path, onnx_dir: Path, stem: str = "model_int8_full") -> Path:
    """Quantizes MatMul, Gemm, AND Gather (embedding table) to 8-bit QUInt8."""
    t0 = time.perf_counter()
    tmp_dir = onnx_dir / f"_tmp_{stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = tmp_dir / f"{stem}.onnx"

    print(f"[{stem}] Running 8-bit dynamic quantization on MatMul, Gemm, and Gather (embed_tokens)...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(tmp_out),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        use_external_data_format=True,
    )

    final_onnx = onnx_dir / f"{stem}.onnx"
    final_data = onnx_dir / f"{stem}.onnx_data"
    if final_onnx.exists():
        final_onnx.unlink()
    if final_data.exists():
        final_data.unlink()

    print(f"[{stem}] Consolidating external weights into {final_data.name}...")
    q_model = onnx.load(str(tmp_out), load_external_data=True)
    n_upgraded = upgrade_reduce_axes_to_opset18(q_model)
    if n_upgraded:
        print(f"[{stem}] Upgraded {n_upgraded} ReduceMean/ReduceL2 nodes to opset 18+ axes input.")
    onnx.save_model(
        q_model,
        str(final_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{stem}.onnx_data",
        size_threshold=1024,
    )
    del q_model
    gc.collect()
    shutil.rmtree(tmp_dir)

    fp32_mb = bundle_size_mb(onnx_dir, "model")
    q_mb = bundle_size_mb(onnx_dir, stem)
    print(
        f"[{stem}] Done in {time.perf_counter() - t0:.1f}s | "
        f"Size: {q_mb:.2f} MB (FP32: {fp32_mb:.2f} MB -> {fp32_mb / max(q_mb, 1e-6):.2f}x smaller)"
    )
    return final_onnx


def quantize_variant(
    fp32_path: Path,
    onnx_dir: Path,
    stem: str,
    bits: int,
    block_size: int,
    is_symmetric: bool,
    accuracy_level: int,
    quantize_gather: bool,
) -> Path:
    t0 = time.perf_counter()
    tmp_dir = onnx_dir / f"_tmp_{stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = tmp_dir / f"{stem}.onnx"

    op_types = ("MatMul", "Gather") if quantize_gather else ("MatMul",)
    quant_axes = (("MatMul", 0), ("Gather", 1)) if quantize_gather else (("MatMul", 0),)

    print(
        f"[{stem}] Quantizing {fp32_path.name} -> bits={bits}, block_size={block_size}, "
        f"symmetric={is_symmetric}, accuracy_level={accuracy_level}, ops={op_types}"
    )

    algo_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=accuracy_level,
        quant_format=quant_utils.QuantFormat.QOperator,
        op_types_to_quantize=op_types,
        quant_axes=quant_axes,
        bits=bits,
    )

    quantizer = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=str(fp32_path),
        algo_config=algo_config,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(tmp_out), use_external_data_format=True)

    del quantizer
    gc.collect()

    final_onnx = onnx_dir / f"{stem}.onnx"
    final_data = onnx_dir / f"{stem}.onnx_data"
    if final_onnx.exists():
        final_onnx.unlink()
    if final_data.exists():
        final_data.unlink()

    print(f"[{stem}] Consolidating external weights into {final_data.name}...")
    q_model = onnx.load(str(tmp_out), load_external_data=True)
    n_upgraded = upgrade_reduce_axes_to_opset18(q_model)
    if n_upgraded:
        print(f"[{stem}] Upgraded {n_upgraded} ReduceMean/ReduceL2 nodes to opset 18+ axes input.")
    onnx.save_model(
        q_model,
        str(final_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{stem}.onnx_data",
        size_threshold=1024,
    )
    del q_model
    gc.collect()
    shutil.rmtree(tmp_dir)

    fp32_mb = bundle_size_mb(onnx_dir, "model")
    q_mb = bundle_size_mb(onnx_dir, stem)
    print(
        f"[{stem}] Done in {time.perf_counter() - t0:.1f}s | "
        f"Size: {q_mb:.2f} MB (FP32: {fp32_mb:.2f} MB -> {fp32_mb / max(q_mb, 1e-6):.2f}x smaller)"
    )
    return final_onnx


def run_sanity_check(out_dir: Path, stems: list[str]) -> None:
    sys.path.insert(0, str(out_dir))
    from bilge_onnx import BilgeOnnxEmbedder

    print("\n=== Sanity Check vs ONNX FP32 ===")
    fp32_embedder = BilgeOnnxEmbedder(out_dir, model_file="onnx/model.onnx")
    ref_q = fp32_embedder.encode_query(SANITY_QUERIES)
    ref_d = fp32_embedder.encode_document(SANITY_DOCS)
    ref_all = np.vstack([ref_q, ref_d])
    del fp32_embedder
    gc.collect()

    onnx_dir = out_dir / "onnx"
    fp32_mb = bundle_size_mb(onnx_dir, "model")

    for stem in stems:
        model_file = f"onnx/{stem}.onnx"
        if not (out_dir / model_file).is_file():
            print(f"[{stem}] Skipped (file not found)")
            continue
        emb = BilgeOnnxEmbedder(out_dir, model_file=model_file)
        t0 = time.perf_counter()
        q = emb.encode_query(SANITY_QUERIES)
        d = emb.encode_document(SANITY_DOCS)
        elapsed = time.perf_counter() - t0
        cur_all = np.vstack([q, d])

        if np.isnan(cur_all).any() or np.isinf(cur_all).any():
            raise RuntimeError(f"[{stem}] NaN/Inf detected!")
        norms = np.linalg.norm(cur_all, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise RuntimeError(f"[{stem}] Non-unit norms: {norms}")

        cos_vs_fp32 = float(np.sum(ref_all * cur_all, axis=1).mean())
        sim = emb.cosine_similarity(q, d)
        argmax = np.argmax(sim, axis=1).tolist()
        size_mb = bundle_size_mb(onnx_dir, stem)
        print(
            f"[{stem}] size={size_mb:.2f} MB ({fp32_mb / size_mb:.2f}x vs FP32) | "
            f"cosine_vs_fp32={cos_vs_fp32:.6f} | argmax={argmax} | encode={elapsed:.3f}s"
        )
        del emb
        gc.collect()


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Advanced block-wise quantization (INT8-Full & INT4 MatMulNBits + GatherBlockQuantized)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "outputs" / "Bilge-embedding-1B-onnx",
        help="Path to the ONNX output package directory.",
    )
    parser.add_argument(
        "--variant",
        choices=("int8_full", "int4", "all", "check"),
        default="all",
        help="Which quantized variant to build or check.",
    )
    parser.add_argument("--block-size", type=int, default=128, help="Quantization block size (32, 64, or 128).")
    parser.add_argument("--accuracy-level", type=int, default=4, help="ORT MatMulNBits accuracy_level (0..4).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    onnx_dir = out_dir / "onnx"
    fp32_path = onnx_dir / "model.onnx"
    if not fp32_path.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {fp32_path}")

    if args.variant in ("int8_full", "all"):
        quantize_int8_full(
            fp32_path=fp32_path,
            onnx_dir=onnx_dir,
            stem="model_int8_full",
        )

    if args.variant in ("int4", "all"):
        quantize_variant(
            fp32_path=fp32_path,
            onnx_dir=onnx_dir,
            stem="model_int4",
            bits=4,
            block_size=args.block_size,
            is_symmetric=True,
            accuracy_level=args.accuracy_level,
            quantize_gather=True,
        )

    if args.variant in ("all", "check"):
        run_sanity_check(out_dir, ["model_int8", "model_int8_full", "model_int4"])


if __name__ == "__main__":
    main()
