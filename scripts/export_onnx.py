import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class BilgeEmbeddingOnnxWrapper(nn.Module):
    """Wraps the bidirectional Llama encoder with mean pooling and L2 normalization."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        emb = (hidden * mask).sum(dim=1) / denom
        sentence_embedding = F.normalize(emb, p=2, dim=1)
        return sentence_embedding, hidden


def copy_metadata_files(root_dir: Path, out_dir: Path) -> None:
    """Copies tokenizer, prompt config, and cleaned config.json to out_dir."""
    flat_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config_sentence_transformers.json",
    ]
    for name in flat_files:
        src = root_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)

    config_data = json.loads((root_dir / "config.json").read_text(encoding="utf-8"))
    config_data.pop("auto_map", None)
    config_data["pad_token_id"] = 2
    (out_dir / "config.json").write_text(
        json.dumps(config_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def verify_onnx_dynamic_shapes(onnx_path: Path) -> None:
    """Verifies dynamic batch/sequence axes and unit L2 norms via ONNX Runtime."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    test_cases = [
        (
            np.array([[0, 12, 45, 78, 99, 102, 200, 300, 400, 500, 1]], dtype=np.int64),
            np.ones((1, 11), dtype=np.int64),
        ),
        (
            rng.integers(3, 1000, size=(3, 24), dtype=np.int64),
            np.array(
                [
                    [1] * 24,
                    [1] * 17 + [0] * 7,
                    [1] * 9 + [0] * 15,
                ],
                dtype=np.int64,
            ),
        ),
    ]
    for idx, (ids, mask) in enumerate(test_cases, start=1):
        sent_emb, last_hidden = sess.run(
            ["sentence_embedding", "last_hidden_state"],
            {"input_ids": ids, "attention_mask": mask},
        )
        norms = np.linalg.norm(sent_emb, axis=1)
        if sent_emb.shape != (ids.shape[0], 2048):
            raise RuntimeError(f"Unexpected shape: {sent_emb.shape}")
        if last_hidden.shape != (ids.shape[0], ids.shape[1], 2048):
            raise RuntimeError(f"Unexpected hidden shape: {last_hidden.shape}")
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise RuntimeError(f"Norms not unit length: {norms}")
        print(
            f"Dynamic shape check #{idx}: input={ids.shape} -> "
            f"sentence_embedding={sent_emb.shape}, norms={np.round(norms, 5).tolist()}"
        )


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export Bilge-embedding-1B to ONNX FP32.")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=default_root,
        help="Path to the local base Bilge-embedding-1B directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "outputs" / "Bilge-embedding-1B-onnx",
        help="Target directory for the ONNX package.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    root_dir = args.base_model.resolve()
    out_dir = args.output_dir.resolve()
    onnx_dir = out_dir / "onnx"
    calib_dir = out_dir / "calibration"
    tmp_dir = onnx_dir / "_tmp_fp32"

    onnx_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model in float32 from {root_dir}...")
    base_model = AutoModel.from_pretrained(
        str(root_dir),
        trust_remote_code=True,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    )
    base_model.config.use_cache = False
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    wrapper = BilgeEmbeddingOnnxWrapper(base_model).eval()

    dummy_ids = torch.randint(3, 1000, (2, 16), dtype=torch.long)
    dummy_mask = torch.tensor([[1] * 16, [1] * 10 + [0] * 6], dtype=torch.long)

    tmp_onnx_path = tmp_dir / "model.onnx"
    print(f"Exporting ONNX graph to temporary directory: {tmp_onnx_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(tmp_onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding", "last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "sentence_embedding": {0: "batch_size"},
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            },
        )

    del wrapper, base_model, dummy_ids, dummy_mask
    gc.collect()

    final_onnx_path = onnx_dir / "model.onnx"
    final_data_path = onnx_dir / "model.onnx_data"
    if final_onnx_path.exists():
        final_onnx_path.unlink()
    if final_data_path.exists():
        final_data_path.unlink()

    print("Consolidating external tensor data into single model.onnx_data file...")
    onnx_model = onnx.load(str(tmp_onnx_path), load_external_data=True)
    onnx.save_model(
        onnx_model,
        str(final_onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx_data",
        size_threshold=1024,
    )
    del onnx_model
    gc.collect()

    shutil.rmtree(tmp_dir)
    copy_metadata_files(root_dir, out_dir)

    onnx_size_mb = final_onnx_path.stat().st_size / (1024 ** 2)
    data_size_mb = final_data_path.stat().st_size / (1024 ** 2)
    print(
        f"Exported FP32 ONNX: {final_onnx_path.name} ({onnx_size_mb:.2f} MB) + "
        f"{final_data_path.name} ({data_size_mb:.2f} MB) = {onnx_size_mb + data_size_mb:.2f} MB total"
    )

    verify_onnx_dynamic_shapes(final_onnx_path)
    print(f"ONNX FP32 export & verification finished in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
