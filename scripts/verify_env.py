import argparse
import sys
import time
from pathlib import Path

import torch
import transformers
import sentence_transformers
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Verify local PyTorch environment for Bilge-embedding-1B.")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=default_root,
        help="Path to the local base Bilge-embedding-1B directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.base_model.resolve()

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"transformers: {transformers.__version__}")
    print(f"sentence-transformers: {sentence_transformers.__version__}")
    print(f"Model directory: {model_dir}")

    use_cuda = torch.cuda.is_available()
    model_kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = SentenceTransformer(
        str(model_dir),
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        processor_kwargs={"local_files_only": True},
    )
    load_elapsed = time.perf_counter() - t0
    print(f"Model loaded in {load_elapsed:.2f}s (device={model.device})")

    queries = [
        "Grip aşısı ne sıklıkla yaptırılmalı?",
        "Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?",
    ]
    documents = [
        "Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.",
        "Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.",
        "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.",
        "Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir.",
    ]

    t1 = time.perf_counter()
    query_emb = model.encode_query(queries)
    doc_emb = model.encode_document(documents)
    if use_cuda:
        torch.cuda.synchronize()
    encode_elapsed = time.perf_counter() - t1

    sim = model.similarity(query_emb, doc_emb)
    preds = sim.argmax(dim=1)

    print(f"Query embedding shape: {tuple(query_emb.shape)}")
    print(f"Document embedding shape: {tuple(doc_emb.shape)}")
    print(f"Encode elapsed: {encode_elapsed:.3f}s")
    print("Similarity matrix:")
    print(sim)
    print(f"Argmax per query: {preds.tolist()}")

    if use_cuda:
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak CUDA memory allocated: {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
