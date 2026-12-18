import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "outputs" / "Bilge-embedding-1B-onnx"
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT_DIR))

from bilge_onnx import BilgeOnnxEmbedder  # noqa: E402


README_QUERIES = [
    "Grip aşısı ne sıklıkla yaptırılmalı?",
    "Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?",
]
README_DOCS = [
    "Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.",
    "Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.",
    "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.",
    "Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir.",
]
README_EXPECTED = [0, 2]

STS_PAIRS = [
    ("Yarınki toplantı iptal edildi.", "Yarın planlanan görüşme yapılmayacak.", 1),
    ("Yarınki toplantı iptal edildi.", "Borsa endeksi yüzde iki yükseldi.", 0),
    ("Siparişim üç gündür kargoda bekliyor.", "Gönderim günlerdir teslim edilmedi.", 1),
    ("Türkiye Cumhuriyet Merkez Bankası faiz kararını açıkladı.", "Milli yüzücü finalde altın madalya kazandı.", 0),
]

CLASSIFICATION_TEXTS = [
    "Kredi kartımın şifresini unuttum, nasıl yenileyebilirim?",
    "Kart şifremi sıfırlamak istiyorum, hangi adımları izlemeliyim?",
    "Siparişim hâlâ elime ulaşmadı, kargo nerede?",
    "Gönderim üç gündür hareket görmüyor, takip edebilir miyim?",
]

CLUSTERING_TEXTS = [
    "Merkez Bankası politika faizini 250 baz puan indirdi.",
    "Borsa İstanbul haftayı yüzde üç yükselişle kapattı.",
    "Milli takım, hazırlık maçında rakibini 3-1 mağlup etti.",
    "Basketbol ligi play-off eşleşmeleri belli oldu.",
]

# 20 Turkish documents across health, law, finance, tech, sports + 8 matching queries
MINI_DOCS = [
    # 0-3: Sağlık
    "Mevsimsel grip aşısı her yıl sonbaharda yapılmalıdır çünkü influenza suşları her sezon değişir.",
    "Hipertansiyon hastalarında günlük sodyum alımının azaltılması ve düzenli aerobik egzersiz kan basıncını düşürür.",
    "Tip 2 diyabet yönetiminde glisemik indeksi düşük besinler tercih edilmeli ve düzenli HbA1c takibi yapılmalıdır.",
    "D vitamini eksikliği kemik erimesi ve kas güçsüzlüğü riskini artırır, güneş ışığından yararlanmak önemlidir.",
    # 4-7: Hukuk
    "İş Kanunu uyarınca bir yıldan beş yıla kadar kıdemi olan işçilere yılda en az on dört gün ücretli izin verilir.",
    "Fazla çalışma sürelerinin toplamı bir yılda iki yüz yetmiş saati aşamaz ve saatlik ücret yüzde elli zamlı ödenir.",
    "KVKK kapsamında açık rıza olmadan özel nitelikli kişisel verilerin işlenmesi kural olarak yasaktır.",
    "Konut kira sözleşmelerinde kiracı kira bedelini sözleşmede kararlaştırılan tarihte ödemekle yükümlüdür.",
    # 8-11: Finans
    "Merkez Bankası politika faizindeki artış mevduat getirilerini yükseltirken kredi maliyetlerini artırır.",
    "Portföy çeşitlendirmesi farklı varlık sınıflarına yatırım yaparak sistematik olmayan riski azaltma stratejisidir.",
    "Katılım bankaları faiz yerine kar ve zarar ortaklığı esasına dayalı finansman modelleri uygular.",
    "Kredi notu yüksek olan şirketler tahvil ihraçlarında daha düşük borçlanma maliyeti avantajı elde eder.",
    # 12-15: Teknoloji
    "ONNX Runtime üzerinde INT8 dinamik niceleme ağırlık boyutunu yaklaşık dört kat küçültür ve CPU çıkarımını hızlandırır.",
    "Vektör veritabanları HNSW gibi grafik tabanlı indeksler kullanarak milyonlarca gömme vektöründe milisaniyeler içinde arama yapar.",
    "Docker konteynerleri uygulamanın kodunu ve tüm bağımlılıklarını izole bir paket içinde çalıştırmayı sağlar.",
    "SQL veritabanlarında B-Tree indeksleri aralık sorgularının ve eşitlik filtrelerinin performansını büyük ölçüde artırır.",
    # 16-19: Spor
    "A Milli Futbol Takımı Avrupa Şampiyonası eleme grubunda deplasmanda üç puanla döndü.",
    "Basketbol Süper Ligi final serisinde ev sahibi ekip son çeyrekteki savunma performansıyla galibiyete ulaştı.",
    "Olimpiyat yüzme seçmelerinde genç sporcu iki yüz metre serbest stilde barajı geçerek kota kazandı.",
    "Voleybol Kadınlar Milletler Ligi final etabında milli takımımız set vermeden yarı finale yükseldi.",
]

MINI_QUERIES = [
    ("Bir çalışanın yılda yapabileceği maksimum fazla mesai kaç saattir?", 5),
    ("Yıllık ücretli izin süresi kıdeme göre en az kaç gündür?", 4),
    ("Tansiyon yüksekliğini kontrol altına almak için ne önerilir?", 1),
    ("Şeker hastaları kan şekeri kontrolü için nasıl beslenmelidir?", 2),
    ("Faizsiz finansman sunan bankalar hangi yöntemi kullanır?", 10),
    ("Yatırımcılar tek bir hisseye bağlı riski nasıl azaltabilir?", 9),
    ("Model ağırlıklarını sıkıştırarak CPU üzerinde hızlı inference almanın yolu nedir?", 12),
    ("Milyonlarca embedding vektörü içinde hızlı benzerlik araması hangi yapıyla yapılır?", 13),
]


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 ** 2) if path.exists() else 0.0


def onnx_bundle_size_mb(onnx_dir: Path, stem: str) -> float:
    return file_size_mb(onnx_dir / f"{stem}.onnx") + file_size_mb(onnx_dir / f"{stem}.onnx_data")


def pairwise_cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    a_n = a / np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-9)
    b_n = b / np.linalg.norm(b, axis=1, keepdims=True).clip(min=1e-9)
    return float(np.sum(a_n * b_n, axis=1).mean())


def evaluate_sts_cls_clu(sim_sts_pos: list[float], sim_sts_neg: list[float], cls_sim: np.ndarray, clu_sim: np.ndarray) -> dict:
    sts_margin = float(np.mean(sim_sts_pos) - np.mean(sim_sts_neg))
    cls_intra = float((cls_sim[0, 1] + cls_sim[2, 3]) / 2.0)
    cls_inter = float((cls_sim[0, 2] + cls_sim[0, 3] + cls_sim[1, 2] + cls_sim[1, 3]) / 4.0)
    clu_intra = float((clu_sim[0, 1] + clu_sim[2, 3]) / 2.0)
    clu_inter = float((clu_sim[0, 2] + clu_sim[0, 3] + clu_sim[1, 2] + clu_sim[1, 3]) / 4.0)
    return {
        "sts_positive_mean": round(float(np.mean(sim_sts_pos)), 4),
        "sts_negative_mean": round(float(np.mean(sim_sts_neg)), 4),
        "sts_margin": round(sts_margin, 4),
        "classification_intra_mean": round(cls_intra, 4),
        "classification_inter_mean": round(cls_inter, 4),
        "clustering_intra_mean": round(clu_intra, 4),
        "clustering_inter_mean": round(clu_inter, 4),
    }


def run_pytorch_baseline(base_model_dir: Path) -> dict:
    use_cuda = torch.cuda.is_available()
    model_kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    model = SentenceTransformer(
        str(base_model_dir),
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        processor_kwargs={"local_files_only": True},
    )
    load_s = time.perf_counter() - t_load

    # Warmup
    _ = model.encode_query(["ısınma sorgusu"], convert_to_numpy=True)
    if use_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    readme_q = model.encode_query(README_QUERIES, convert_to_numpy=True).astype(np.float32)
    readme_d = model.encode_document(README_DOCS, convert_to_numpy=True).astype(np.float32)
    mini_q = model.encode_query([q for q, _ in MINI_QUERIES], convert_to_numpy=True).astype(np.float32)
    mini_d = model.encode_document(MINI_DOCS, batch_size=8, convert_to_numpy=True).astype(np.float32)
    if use_cuda:
        torch.cuda.synchronize()
    encode_s = time.perf_counter() - t0

    sts_a = model.encode([p[0] for p in STS_PAIRS], prompt_name="sts", convert_to_numpy=True).astype(np.float32)
    sts_b = model.encode([p[1] for p in STS_PAIRS], prompt_name="sts", convert_to_numpy=True).astype(np.float32)
    cls_e = model.encode(CLASSIFICATION_TEXTS, prompt_name="classification", convert_to_numpy=True).astype(np.float32)
    clu_e = model.encode(CLUSTERING_TEXTS, prompt_name="clustering", convert_to_numpy=True).astype(np.float32)

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0

    readme_sim = BilgeOnnxEmbedder.cosine_similarity(readme_q, readme_d)
    readme_preds = np.argmax(readme_sim, axis=1).tolist()
    mini_sim = BilgeOnnxEmbedder.cosine_similarity(mini_q, mini_d)
    mini_preds = np.argmax(mini_sim, axis=1).tolist()
    mini_expected = [exp for _, exp in MINI_QUERIES]
    mini_top1 = sum(int(p == e) for p, e in zip(mini_preds, mini_expected)) / len(mini_expected)

    sts_sims = [float(np.dot(a, b)) for a, b in zip(sts_a, sts_b)]
    sts_pos = [s for s, (_, _, y) in zip(sts_sims, STS_PAIRS) if y == 1]
    sts_neg = [s for s, (_, _, y) in zip(sts_sims, STS_PAIRS) if y == 0]
    tasks = evaluate_sts_cls_clu(
        sts_pos,
        sts_neg,
        BilgeOnnxEmbedder.cosine_similarity(cls_e, cls_e),
        BilgeOnnxEmbedder.cosine_similarity(clu_e, clu_e),
    )

    del model
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "metrics": {
            "backend": "PyTorch BF16 (CUDA)" if use_cuda else "PyTorch FP32 (CPU)",
            "disk_size_mb": round(file_size_mb(base_model_dir / "model.safetensors"), 2),
            "load_time_s": round(load_s, 3),
            "retrieval_encode_s": round(encode_s, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "readme_argmax": readme_preds,
            "readme_top1_acc": sum(int(p == e) for p, e in zip(readme_preds, README_EXPECTED)) / len(README_EXPECTED),
            "mini_retrieval_top1_acc": round(mini_top1, 4),
            **tasks,
        },
        "arrays": {
            "readme_q": readme_q,
            "readme_d": readme_d,
            "mini_q": mini_q,
            "mini_d": mini_d,
            "mini_sim": mini_sim,
        },
    }


def run_onnx_variant(name: str, model_file: str, stem: str, ref_arrays: dict, out_dir: Path) -> dict:
    t_load = time.perf_counter()
    embedder = BilgeOnnxEmbedder(out_dir, model_file=model_file, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t_load

    _ = embedder.encode_query(["ısınma sorgusu"])

    t0 = time.perf_counter()
    readme_q = embedder.encode_query(README_QUERIES, batch_size=8)
    readme_d = embedder.encode_document(README_DOCS, batch_size=8)
    mini_q = embedder.encode_query([q for q, _ in MINI_QUERIES], batch_size=8)
    mini_d = embedder.encode_document(MINI_DOCS, batch_size=8)
    encode_s = time.perf_counter() - t0

    sts_a = embedder.encode([p[0] for p in STS_PAIRS], prompt_name="sts", batch_size=8)
    sts_b = embedder.encode([p[1] for p in STS_PAIRS], prompt_name="sts", batch_size=8)
    cls_e = embedder.encode(CLASSIFICATION_TEXTS, prompt_name="classification", batch_size=8)
    clu_e = embedder.encode(CLUSTERING_TEXTS, prompt_name="clustering", batch_size=8)

    readme_sim = embedder.cosine_similarity(readme_q, readme_d)
    readme_preds = np.argmax(readme_sim, axis=1).tolist()
    mini_sim = embedder.cosine_similarity(mini_q, mini_d)
    mini_preds = np.argmax(mini_sim, axis=1).tolist()
    mini_expected = [exp for _, exp in MINI_QUERIES]
    mini_top1 = sum(int(p == e) for p, e in zip(mini_preds, mini_expected)) / len(mini_expected)

    ref_all = np.vstack([ref_arrays["readme_q"], ref_arrays["readme_d"], ref_arrays["mini_q"], ref_arrays["mini_d"]])
    cur_all = np.vstack([readme_q, readme_d, mini_q, mini_d])
    cosine_fidelity = pairwise_cosine_mean(ref_all, cur_all)

    sts_sims = [float(np.dot(a, b)) for a, b in zip(sts_a, sts_b)]
    sts_pos = [s for s, (_, _, y) in zip(sts_sims, STS_PAIRS) if y == 1]
    sts_neg = [s for s, (_, _, y) in zip(sts_sims, STS_PAIRS) if y == 0]
    tasks = evaluate_sts_cls_clu(
        sts_pos,
        sts_neg,
        embedder.cosine_similarity(cls_e, cls_e),
        embedder.cosine_similarity(clu_e, clu_e),
    )

    metrics = {
        "backend": name,
        "disk_size_mb": round(onnx_bundle_size_mb(out_dir / "onnx", stem), 2),
        "load_time_s": round(load_s, 3),
        "retrieval_encode_s": round(encode_s, 3),
        "cosine_fidelity_vs_pytorch": round(cosine_fidelity, 6),
        "readme_argmax": readme_preds,
        "readme_top1_acc": sum(int(p == e) for p, e in zip(readme_preds, README_EXPECTED)) / len(README_EXPECTED),
        "mini_retrieval_top1_acc": round(mini_top1, 4),
        "argmax_agreement_vs_pytorch": round(
            sum(int(p == np.argmax(ref_arrays["mini_sim"][i])) for i, p in enumerate(mini_preds)) / len(mini_preds),
            4,
        ),
        **tasks,
    }

    arrays = {
        "mini_q": mini_q,
        "mini_d": mini_d,
        "mini_sim": mini_sim,
    }

    del embedder
    gc.collect()
    return {"metrics": metrics, "arrays": arrays}


def evaluate_embedding_quantization(
    mini_q_fp32: np.ndarray,
    mini_d_fp32: np.ndarray,
    out_dir: Path = OUT_DIR,
) -> dict:
    ranges = np.load(out_dir / "calibration" / "int8_ranges.npy", allow_pickle=False).astype(np.float32)
    mini_expected = [exp for _, exp in MINI_QUERIES]

    sim_fp32 = BilgeOnnxEmbedder.cosine_similarity(mini_q_fp32, mini_d_fp32)
    fp32_flat = sim_fp32.flatten()

    mini_q_int8 = BilgeOnnxEmbedder.quantize_embeddings(mini_q_fp32, precision="int8", ranges=ranges)
    mini_d_int8 = BilgeOnnxEmbedder.quantize_embeddings(mini_d_fp32, precision="int8", ranges=ranges)
    sim_int8 = BilgeOnnxEmbedder.cosine_similarity(mini_q_int8, mini_d_int8)
    int8_flat = sim_int8.flatten()

    mini_q_ubinary = BilgeOnnxEmbedder.quantize_embeddings(mini_q_fp32, precision="ubinary")
    mini_d_ubinary = BilgeOnnxEmbedder.quantize_embeddings(mini_d_fp32, precision="ubinary")
    sim_ubinary = BilgeOnnxEmbedder.hamming_similarity(mini_q_ubinary, mini_d_ubinary)
    ubinary_flat = sim_ubinary.flatten()

    two_stage = BilgeOnnxEmbedder.two_stage_search(
        mini_q_fp32,
        mini_d_ubinary,
        mini_d_int8,
        top_k_candidates=5,
        top_k=1,
    )
    two_stage_preds = [res[0][0] for res in two_stage]

    def summary_row(prec: str, bytes_per_vec: int, preds: list[int], sim_flat: np.ndarray) -> dict:
        acc = sum(int(p == e) for p, e in zip(preds, mini_expected)) / len(mini_expected)
        pear = float(pearsonr(fp32_flat, sim_flat).statistic)
        spear = float(spearmanr(fp32_flat, sim_flat).statistic)
        mem_1m_gb = (bytes_per_vec * 1_000_000) / (1024 ** 3)
        return {
            "precision": prec,
            "bytes_per_vector": bytes_per_vec,
            "compression_vs_fp32": f"{8192 // bytes_per_vec}x",
            "storage_1m_vectors_gb": round(mem_1m_gb, 3),
            "mini_retrieval_top1_acc": round(acc, 4),
            "pearson_vs_fp32": round(pear, 5),
            "spearman_vs_fp32": round(spear, 5),
        }

    return {
        "float32": summary_row("float32", 8192, np.argmax(sim_fp32, axis=1).tolist(), fp32_flat),
        "int8": summary_row("int8", 2048, np.argmax(sim_int8, axis=1).tolist(), int8_flat),
        "ubinary": summary_row("ubinary", 256, np.argmax(sim_ubinary, axis=1).tolist(), ubinary_flat),
        "two_stage_ubinary_plus_int8": {
            "storage_1m_vectors_gb": round(((256 + 2048) * 1_000_000) / (1024 ** 3), 3),
            "top_k_candidates": 5,
            "mini_retrieval_top1_acc": round(
                sum(int(p == e) for p, e in zip(two_stage_preds, mini_expected)) / len(mini_expected),
                4,
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch, ONNX FP32/INT8, and quantized embeddings.")
    parser.add_argument("--base-model", type=Path, default=ROOT_DIR, help="Path to local PyTorch base model.")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Path to ONNX output package.")
    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional custom path to save benchmark JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model.resolve()
    out_dir = args.output_dir.resolve()

    print("=== 1/4 Running PyTorch BF16 Baseline ===")
    pt_res = run_pytorch_baseline(base_model_dir)
    print(json.dumps(pt_res["metrics"], indent=2, ensure_ascii=False))

    print("\n=== 2/4 Running ONNX FP32 (CPU) ===")
    onnx_fp32_res = run_onnx_variant("ONNX FP32 (CPU)", "onnx/model.onnx", "model", pt_res["arrays"], out_dir)
    print(json.dumps(onnx_fp32_res["metrics"], indent=2, ensure_ascii=False))

    print("\n=== 3/4 Running ONNX INT8 (CPU) ===")
    onnx_int8_res = run_onnx_variant("ONNX INT8 (CPU)", "onnx/model_int8.onnx", "model_int8", pt_res["arrays"], out_dir)
    speedup = onnx_fp32_res["metrics"]["retrieval_encode_s"] / max(onnx_int8_res["metrics"]["retrieval_encode_s"], 1e-6)
    onnx_int8_res["metrics"]["speedup_vs_onnx_fp32"] = round(speedup, 2)
    print(json.dumps(onnx_int8_res["metrics"], indent=2, ensure_ascii=False))

    print("\n=== 4/4 Evaluating Embedding Quantization (on ONNX INT8 outputs) ===")
    emb_quant = evaluate_embedding_quantization(
        onnx_int8_res["arrays"]["mini_q"],
        onnx_int8_res["arrays"]["mini_d"],
        out_dir=out_dir,
    )
    print(json.dumps(emb_quant, indent=2, ensure_ascii=False))

    results = {
        "pytorch_baseline": pt_res["metrics"],
        "onnx_fp32": onnx_fp32_res["metrics"],
        "onnx_int8": onnx_int8_res["metrics"],
        "embedding_quantization": emb_quant,
    }
    out_json = (args.results_json or (out_dir / "benchmarks" / "benchmark_results.json")).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_json}")


if __name__ == "__main__":
    main()
