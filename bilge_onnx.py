import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PrecisionType = Literal["float32", "int8", "uint8", "binary", "ubinary"]

_VALID_PRECISIONS = ("float32", "int8", "uint8", "binary", "ubinary")
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


class BilgeOnnxEmbedder:
    """Zero-PyTorch ONNX Runtime embedder for Bilge-embedding-1B."""

    def __init__(
        self,
        model_dir: str | Path,
        model_file: str = "onnx/model_int8.onnx",
        providers: list[str] | None = None,
        max_length: int = 8192,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        self.model_dir = Path(model_dir).resolve()
        candidate = (self.model_dir / model_file).resolve()
        if not candidate.is_relative_to(self.model_dir):
            raise ValueError("model_file must stay within model_dir")
        if not candidate.is_file():
            raise FileNotFoundError(f"ONNX model not found: {candidate}")
        self.model_path = candidate

        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = self.tokenizer.token_to_id("<|pad|>")
        if pad_id is None:
            pad_id = 2
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<|pad|>")
        self.tokenizer.enable_truncation(max_length=max_length)

        st_cfg_path = self.model_dir / "config_sentence_transformers.json"
        if st_cfg_path.is_file():
            st_cfg = json.loads(st_cfg_path.read_text(encoding="utf-8"))
            self.prompts: dict[str, str] = st_cfg.get("prompts", {})
        else:
            self.prompts = {}

        ranges_path = self.model_dir / "calibration" / "int8_ranges.npy"
        if ranges_path.is_file():
            ranges = np.load(ranges_path, allow_pickle=False).astype(np.float32)
            if ranges.ndim != 2 or ranges.shape[0] != 2:
                raise ValueError(
                    f"Invalid calibration ranges shape {ranges.shape}; expected (2, embedding_dim)"
                )
            self.calibration_ranges: np.ndarray | None = ranges
        else:
            self.calibration_ranges = None

        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        out_shape = self.session.get_outputs()[0].shape
        self.embedding_dim: int = (
            int(out_shape[-1])
            if out_shape and isinstance(out_shape[-1], int) and out_shape[-1] > 0
            else 2048
        )

    def _resolve_prompt(self, prompt_name: str | None, prompt: str | None) -> str:
        if prompt is not None:
            return prompt
        if prompt_name is not None:
            if prompt_name not in self.prompts:
                raise ValueError(
                    f"Unknown prompt_name {prompt_name!r}. Available: {list(self.prompts.keys())}"
                )
            return self.prompts[prompt_name]
        return ""

    @staticmethod
    def quantize_embeddings(
        embeddings: np.ndarray,
        precision: PrecisionType = "float32",
        ranges: np.ndarray | None = None,
    ) -> np.ndarray:
        """Quantizes float32 embeddings using Sentence-Transformers-compatible formulas."""
        if precision not in _VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision: {precision!r}")

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}")

        dim = arr.shape[1]
        if ranges is not None:
            ranges_arr = np.asarray(ranges, dtype=np.float32)
            if ranges_arr.ndim != 2 or ranges_arr.shape != (2, dim):
                raise ValueError(
                    f"Invalid ranges shape {ranges_arr.shape}; expected (2, {dim})"
                )
        else:
            ranges_arr = None

        if arr.shape[0] == 0:
            if precision == "float32":
                return np.empty((0, dim), dtype=np.float32)
            if precision == "int8":
                return np.empty((0, dim), dtype=np.int8)
            if precision == "uint8":
                return np.empty((0, dim), dtype=np.uint8)
            packed_dim = (dim + 7) // 8
            if precision == "binary":
                return np.empty((0, packed_dim), dtype=np.int8)
            return np.empty((0, packed_dim), dtype=np.uint8)

        if precision == "float32":
            return arr

        if precision in ("int8", "uint8"):
            if ranges_arr is None:
                ranges_arr = np.vstack((np.min(arr, axis=0), np.max(arr, axis=0)))
            starts = ranges_arr[0, :]
            steps = (ranges_arr[1, :] - ranges_arr[0, :]) / 255.0
            steps = np.where(steps == 0, 1.0, steps)
            q_vals = np.clip(np.floor((arr - starts) / steps), 0, 255)
            if precision == "uint8":
                return q_vals.astype(np.uint8)
            return (q_vals - 128).astype(np.int8)

        if precision == "binary":
            return (np.packbits(arr > 0, axis=-1).reshape(arr.shape[0], -1) - 128).astype(np.int8)

        return np.packbits(arr > 0, axis=-1).reshape(arr.shape[0], -1)

    def encode(
        self,
        texts: str | Sequence[str],
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 16,
        precision: PrecisionType = "float32",
        ranges: np.ndarray | None = None,
    ) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if precision not in _VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision: {precision!r}")

        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = list(texts)

        effective_ranges = ranges if ranges is not None else self.calibration_ranges
        if not text_list:
            return self.quantize_embeddings(
                np.empty((0, self.embedding_dim), dtype=np.float32),
                precision=precision,
                ranges=effective_ranges,
            )

        prefix = self._resolve_prompt(prompt_name, prompt)
        prepared = [prefix + t for t in text_list]

        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(prepared), batch_size):
            batch_texts = prepared[start : start + batch_size]
            encodings = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            (sent_emb,) = self.session.run(
                ["sentence_embedding"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )
            all_embeddings.append(sent_emb.astype(np.float32, copy=False))

        fp32_embeddings = np.vstack(all_embeddings)
        return self.quantize_embeddings(
            fp32_embeddings,
            precision=precision,
            ranges=effective_ranges,
        )

    def encode_query(
        self,
        texts: str | Sequence[str],
        batch_size: int = 16,
        precision: PrecisionType = "float32",
    ) -> np.ndarray:
        return self.encode(texts, prompt_name="query", batch_size=batch_size, precision=precision)

    def encode_document(
        self,
        texts: str | Sequence[str],
        batch_size: int = 16,
        precision: PrecisionType = "float32",
    ) -> np.ndarray:
        return self.encode(texts, prompt_name="document", batch_size=batch_size, precision=precision)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Computes pairwise cosine similarity for float32, int8, or uint8 embeddings."""
        a_f = np.asarray(a, dtype=np.float32)
        b_f = np.asarray(b, dtype=np.float32)
        if a_f.ndim != 2 or b_f.ndim != 2:
            raise ValueError(f"Expected 2D arrays, got {a_f.shape} and {b_f.shape}")
        if a_f.shape[1] != b_f.shape[1]:
            raise ValueError(
                f"Embedding dimensions must match, got {a_f.shape[1]} and {b_f.shape[1]}"
            )
        if a_f.shape[0] == 0 or b_f.shape[0] == 0:
            return np.empty((a_f.shape[0], b_f.shape[0]), dtype=np.float32)

        a_norm = np.linalg.norm(a_f, axis=1, keepdims=True).clip(min=1e-9)
        b_norm = np.linalg.norm(b_f, axis=1, keepdims=True).clip(min=1e-9)
        return (a_f / a_norm) @ (b_f / b_norm).T

    @staticmethod
    def hamming_similarity(a_ubinary: np.ndarray, b_ubinary: np.ndarray) -> np.ndarray:
        """Computes normalized bit-level Hamming similarity in [0, 1] for uint8 packed binary vectors."""
        a_u = np.asarray(a_ubinary, dtype=np.uint8)
        b_u = np.asarray(b_ubinary, dtype=np.uint8)
        if a_u.ndim != 2 or b_u.ndim != 2:
            raise ValueError(f"Expected 2D arrays, got {a_u.shape} and {b_u.shape}")
        if a_u.shape[1] == 0 or a_u.shape[1] != b_u.shape[1]:
            raise ValueError(
                f"Packed byte widths must be positive and equal, got {a_u.shape[1]} and {b_u.shape[1]}"
            )
        if a_u.shape[0] == 0 or b_u.shape[0] == 0:
            return np.empty((a_u.shape[0], b_u.shape[0]), dtype=np.float32)

        xor = np.bitwise_xor(a_u[:, None, :], b_u[None, :, :])
        hamming_dist = _POPCOUNT_LUT[xor].sum(axis=-1)
        num_bits = a_u.shape[1] * 8
        return 1.0 - (hamming_dist.astype(np.float32) / float(num_bits))

    @classmethod
    def two_stage_search(
        cls,
        query_fp32: np.ndarray,
        doc_ubinary: np.ndarray,
        doc_rescore: np.ndarray,
        top_k_candidates: int = 10,
        top_k: int = 3,
    ) -> list[list[tuple[int, float]]]:
        """Filters candidates via binary Hamming similarity, then rescores with int8/float32 vectors."""
        if top_k_candidates <= 0 or top_k <= 0:
            raise ValueError("top_k_candidates and top_k must be positive")

        q_arr = np.asarray(query_fp32, dtype=np.float32)
        d_bin = np.asarray(doc_ubinary, dtype=np.uint8)
        d_res = np.asarray(doc_rescore)
        if q_arr.ndim != 2 or d_bin.ndim != 2 or d_res.ndim != 2:
            raise ValueError("query_fp32, doc_ubinary, and doc_rescore must be 2D arrays")
        if d_bin.shape[0] != d_res.shape[0]:
            raise ValueError(
                f"doc_ubinary ({d_bin.shape[0]}) and doc_rescore ({d_res.shape[0]}) row counts must match"
            )
        if q_arr.shape[0] == 0:
            return []
        if d_bin.shape[0] == 0:
            return [[] for _ in range(q_arr.shape[0])]

        query_ubinary = cls.quantize_embeddings(q_arr, precision="ubinary")
        coarse_scores = cls.hamming_similarity(query_ubinary, d_bin)

        num_docs = d_bin.shape[0]
        k_cand = min(top_k_candidates, num_docs)
        k_out = min(top_k, k_cand)

        results: list[list[tuple[int, float]]] = []
        for qi in range(q_arr.shape[0]):
            if k_cand >= num_docs:
                cand_idx = np.arange(num_docs)
            else:
                cand_idx = np.argpartition(-coarse_scores[qi], k_cand - 1)[:k_cand]
            fine_scores = cls.cosine_similarity(q_arr[qi : qi + 1], d_res[cand_idx])[0]
            order = np.argsort(-fine_scores)[:k_out]
            results.append([(int(cand_idx[o]), float(fine_scores[o])) for o in order])
        return results
