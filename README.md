# Bilge-embedding-1B ONNX (INT8 & Quantized Embeddings) — Kaynak Kod Deposu

> **Built with Bilge — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)** *(Bilge ile geliştirilmiştir)*

Bu depo, **TÜBİTAK BİLGEM** tarafından geliştirilen [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) Türkçe metin gömme (embedding) modelini **ONNX FP32 / INT8** formatına dönüştürmek, **kalibreli INT8 (4x) & Binary (32x)** vektör niceleme aralıklarını hesaplamak, doğrulamak ve **PyTorch / Transformers bağımlılığı olmadan** CPU üzerinde çalıştırmak için hazırlanan açık kaynaklı kodları, kalibrasyon verilerini ve benchmark sonuçlarını içerir.

- **ONNX Model Ağırlıkları (Hugging Face):** `https://huggingface.co/<KULLANICI_ADINIZ>/<HF_MODEL_REPOSU>` *(Yüklediğiniz Hugging Face model adresinizle güncelleyin)*
- **Temel Model (TÜBİTAK BİLGEM):** [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)

---

## Depo Yapısı

```text
.
├── .gitattributes
├── .gitignore
├── LICENSE                         # Kod deposu lisansı (Apache-2.0)
├── NOTICE                          # TÜBİTAK BİLGEM atıf ve lisans bilgilendirmesi
├── README.md
├── bilge_onnx.py                   # Sıfır-PyTorch ONNX Runtime çıkarım ve niceleme sınıfı
├── requirements.txt                # Dönüştürme, niceleme, kalibrasyon ve benchmark bağımlılıkları
├── requirements-inference.txt      # Yalnızca çıkarım (inference) için hafif bağımlılıklar
├── calibration/
│   ├── calibration_meta.json       # 167 örneklik kalibrasyon kümesi özet metrikleri
│   └── int8_ranges.npy             # (2, 2048) boyutlu Türkçe INT8 vektör niceleme aralıkları
├── sonuclar/
│   └── benchmark_results.json      # PyTorch BF16, ONNX FP32/INT8 ve vektör niceleme sonuçları
└── scripts/
    ├── verify_env.py               # PyTorch / CUDA ortam ve temel model doğrulama betiği
    ├── export_onnx.py              # PyTorch -> ONNX FP32 dışa aktarım (Mean Pooling + L2 Norm dahil)
    ├── quantize_onnx.py            # ONNX FP32 -> ONNX INT8 (QUInt8, MatMul/Gemm) dinamik niceleme
    ├── calibrate_embeddings.py     # Çok alanlı Türkçe kalibrasyon kümesi ile int8_ranges.npy üretimi
    └── benchmark_optimized.py      # Doğruluk, hız ve vektör niceleme benchmark betiği
```

---

## Öne Çıkan Özellikler

- **Graf İçi Pooling & Normalizasyon:** `export_onnx.py`, çift yönlü (bidirectional) Llama gövdesine **Mean Pooling** ve **L2 Normalizasyon** adımlarını doğrudan ONNX grafı içine gömer. PyTorch `BF16` referansıyla **`0.999960` kosinüs uyumu** sağlar.
- **ONNX INT8 Dinamik Niceleme (`QUInt8`):** `MatMul` ve `Gemm` katmanları x86 işlemciler için sıkıştırılır:
  - ONNX FP32'ye göre **2.36x daha küçük** (`2054.33 MB` vs `4837.95 MB`)
  - CPU üzerinde **1.69x daha hızlı encode**, **4.0x daha hızlı yükleme** (`2.787s` vs `11.164s`)
  - PyTorch `BF16` ile **`0.981226` kosinüs uyumu** ve **%100 Top-1 retrieval başarımı**
- **Sıfır PyTorch Çıkarım (`bilge_onnx.py`):** Üretim ortamında yalnızca `onnxruntime`, `tokenizers` ve `numpy` ile çalışır.
- **Kalibreli INT8 (4x) & Binary (32x) Embedding Niceleme + İki Aşamalı Arama:** `calibration/int8_ranges.npy` ile vektör başına bellek maliyeti `8192 B` -> `2048 B` (`int8`) veya `256 B` (`ubinary`) seviyesine iner; `two_stage_search()` ile `ubinary` Hamming ön elemesi + `int8` yeniden puanlama yapılır.

---

## Hızlı Başlangıç (Çıkarım / Inference)

### 1. Hafif Kurulum (PyTorch Gerekmez)

```bash
pip install -r requirements-inference.txt
```

### 2. ONNX Model Dosyalarını İndirme

Hugging Face deposundaki `onnx/`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `config.json` ve `config_sentence_transformers.json` dosyalarını yerel bir klasöre (ör. `./Bilge-embedding-1B-onnx`) indirin. Bu depodaki `calibration/` klasörü de aynı dizinde bulunduğunda `BilgeOnnxEmbedder` kalibrasyon aralıklarını otomatik yükler:

```bash
huggingface-cli download <KULLANICI_ADINIZ>/<HF_MODEL_REPOSU> --local-dir ./Bilge-embedding-1B-onnx
```

### 3. Temel Kullanım ve İki Aşamalı Arama

```python
from bilge_onnx import BilgeOnnxEmbedder

embedder = BilgeOnnxEmbedder("./Bilge-embedding-1B-onnx", model_file="onnx/model_int8.onnx")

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

q_emb = embedder.encode_query(queries)
d_emb = embedder.encode_document(documents)
scores = embedder.cosine_similarity(q_emb, d_emb)
print("En iyi eşleşmeler:", scores.argmax(axis=1))  # [0, 2]

# 32x Binary + 4x INT8 İki Aşamalı Arama
doc_ubinary = embedder.encode_document(documents, precision="ubinary")
doc_int8 = embedder.encode_document(documents, precision="int8")
query_fp32 = embedder.encode_query(["Grip aşısı hangi sıklıkta yapılmalı?"], precision="float32")

results = embedder.two_stage_search(
    query_fp32=query_fp32,
    doc_ubinary=doc_ubinary,
    doc_rescore=doc_int8,
    top_k_candidates=2,
    top_k=1,
)
print(results)
```

---

## Sıfırdan Yeniden Üretilebilirlik (Reproducibility)

ONNX dönüşümünü, INT8 nicelemeyi, kalibrasyonu ve benchmark ölçümlerini kendi makinenizde yeniden çalıştırmak için:

1. Temel modeli indirin (önce [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) lisans şartlarını kabul etmelisiniz):

```bash
pip install -r requirements.txt
huggingface-cli download BILGEM-AI/Bilge-embedding-1B --local-dir ./Bilge-embedding-1B-base
```

2. Betikleri sırasıyla çalıştırın:

```bash
# 1. Ortam ve temel model doğrulaması
python scripts/verify_env.py --base-model ./Bilge-embedding-1B-base

# 2. PyTorch -> ONNX FP32 dışa aktarım
python scripts/export_onnx.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 3. ONNX FP32 -> ONNX INT8 dinamik niceleme
python scripts/quantize_onnx.py --onnx-dir ./outputs/Bilge-embedding-1B-onnx/onnx

# 4. 167 örneklik Türkçe kalibrasyon kümesiyle int8_ranges.npy hesaplama
python scripts/calibrate_embeddings.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 5. Tüm sürümleri doğrulama ve sonuclar/benchmark_results.json üretme
python scripts/benchmark_optimized.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx --results-json ./sonuclar/benchmark_results.json
```

---

## Benchmark Sonuçları

Ayrıntılı ham çıktılar [`sonuclar/benchmark_results.json`](sonuclar/benchmark_results.json) dosyasında yer alır. Ölçümler yerel Windows ortamında (`PyTorch BF16` için `CUDA`, `ONNX FP32` ve `ONNX INT8` için `CPUExecutionProvider`) gerçekleştirilmiştir.

### 1. Çalışma Zamanı Karşılaştırması

| Sürüm | Disk Boyutu | Yükleme Süresi | Retrieval Encode Süresi | PyTorch ile Kosinüs Uyumu | README Argmax | Mini-Retrieval Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **PyTorch BF16 (CUDA)** | 2418.64 MB | 1.666s | 0.195s | 1.000000 | `[0, 2]` | 100.0% |
| **ONNX FP32 (CPU)** | 4837.95 MB | 11.164s | 4.567s | 0.999960 | `[0, 2]` | 100.0% |
| **ONNX INT8 (CPU)** | **2054.33 MB** | **2.787s** *(4.0x hızlı)* | **2.706s** *(1.69x hızlı)* | **0.981226** | `[0, 2]` | **100.0%** |

### 2. Görev Ayrım Metrikleri (STS / Classification / Clustering)

| Sürüm | STS Pozitif Ort. | STS Negatif Ort. | STS Marjı | Sınıflandırma (İçi / Dışı) | Kümeleme (İçi / Dışı) |
|---|---:|---:|---:|---:|---:|
| **PyTorch BF16 (CUDA)** | 0.7794 | 0.2940 | 0.4854 | 0.7517 / 0.4227 | 0.6409 / 0.4778 |
| **ONNX FP32 (CPU)** | 0.7816 | 0.2956 | 0.4860 | 0.7529 / 0.4228 | 0.6412 / 0.4777 |
| **ONNX INT8 (CPU)** | 0.7790 | 0.3020 | 0.4770 | 0.7458 / 0.4274 | 0.6277 / 0.4763 |

### 3. Embedding Vektör Niceleme (ONNX INT8 Çıktıları Üzerinde)

| Hassasiyet | Vektör Boyutu | Sıkıştırma | 1M Vektör Belleği | Mini-Retrieval Top-1 | Pearson (vs FP32) | Spearman (vs FP32) |
|---|---:|---:|---:|---:|---:|---:|
| `float32` | 8192 B | 1x | 7.629 GiB | 100.0% | 1.00000 | 1.00000 |
| `int8` *(kalibreli)* | 2048 B | **4x** | **1.907 GiB** | 100.0% | 0.98744 | 0.94323 |
| `ubinary` *(bit-packed)* | 256 B | **32x** | **0.238 GiB** (~244 MiB) | 100.0% | 0.98292 | 0.92482 |
| `ubinary` + `int8` *(2 aşamalı)* | 256 + 2048 B | 3.56x | 2.146 GiB | 100.0% | — | — |

---

## Lisans ve Marka Bildirimi

- **Kaynak Kodlar:** Bu depodaki dönüştürme, niceleme, kalibrasyon, benchmark ve çıkarım betikleri **Apache License 2.0** ([`LICENSE`](LICENSE)) ile lisanslanmıştır.
- **Model Ağırlıkları:** Temel [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) modeli ve bu betiklerle üretilen ONNX ağırlıkları **TÜBİTAK Bilge Community License Agreement (`bilge-community-1.0`)** lisansına tabidir ([bilge.gov.tr/license](https://bilge.gov.tr/license)). Türev modellerin adlandırılmasında ve dağıtımında TÜBİTAK BİLGEM marka/isimlendirme kurallarına ve [`NOTICE`](NOTICE) bildirimine uyulmalıdır.

---

## Atıf (Citation)

```bibtex
@misc{bilge2026,
  title        = {Bilge: A Family of Turkish-First Large Language Models},
  author       = {{TÜBİTAK BİLGEM Bilge Team}},
  year         = {2026},
  publisher    = {TÜBİTAK BİLGEM}
}
```
