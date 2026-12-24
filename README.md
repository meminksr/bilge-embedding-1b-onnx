# meminksr-Bilge-embedding-1B-ONNX — Kaynak Kod Deposu

> **Bilge ile geliştirilmiştir — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)**  
> **Built with Bilge — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)**

Bu depo, **TÜBİTAK BİLGEM** tarafından geliştirilen [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) Türkçe metin gömme (embedding) modelini **ONNX FP32 / INT8** formatına dönüştürmek, **kalibreli INT8 (4x) & Binary (32x)** vektör niceleme aralıklarını hesaplamak, doğrulamak ve **PyTorch / Transformers bağımlılığı olmadan** CPU üzerinde çalıştırmak için hazırlanan bağımsız bir topluluk projesidir *(resmi bir TÜBİTAK BİLGEM yayını değildir)*.

- **ONNX Tam Nicelenmiş Ağırlıklar (`INT8-Full` 1.21 GB & `INT4` 643 MB — Önerilen):** [meminksr/meminksr-Bilge-embedding-1B-ONNX-Full](https://huggingface.co/meminksr/meminksr-Bilge-embedding-1B-ONNX-Full)
- **ONNX FP32 & Klasik INT8 Ağırlıkları (Hugging Face):** [meminksr/meminksr-Bilge-embedding-1B-ONNX](https://huggingface.co/meminksr/meminksr-Bilge-embedding-1B-ONNX)
- **Temel Model (TÜBİTAK BİLGEM):** [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)

---

## Öne Çıkan Özellikler

- **Graf İçi Pooling & Normalizasyon:** `export_onnx.py`, çift yönlü (bidirectional) Llama gövdesine **Mean Pooling** ve **L2 Normalizasyon** adımlarını doğrudan ONNX grafı içine gömer. PyTorch `BF16` referansıyla **`0.999960` kosinüs uyumu** sağlar.
- **ONNX INT8 Dinamik Niceleme (`QUInt8`):** `MatMul` ve `Gemm` katmanları x86 işlemciler için sıkıştırılır:
  - ONNX FP32'ye göre **2.36x daha küçük** (`2054.33 MB` vs `4837.95 MB`)
  - CPU üzerinde **1.69x daha hızlı encode**, **4.0x daha hızlı yükleme** (`2.787s` vs `11.164s`)
  - PyTorch `BF16` ile **`0.981226` kosinüs uyumu** ve **%100 Top-1 retrieval başarımı**
- **Tam 8-bit (`model_int8_full.onnx`) ve 4-bit (`model_int4.onnx`) Niceleme:** `scripts/quantize_onnx_advanced.py` ile 144K kelimelik gömme tablosu (`Gather`) da nicelenir:
  - `model_int8_full.onnx` (`MatMul` + `Gather`, 8-bit): **`1210.58 MB`** (FP32'ye göre **4.00x** küçük, FP32 kosinüs uyumu `0.986655`)
  - `model_int4.onnx` (`MatMulNBits` + `GatherBlockQuantized`, 4-bit, `block_size=128`): **`643.40 MB`** (FP32'ye göre **7.52x** küçük, FP32 kosinüs uyumu `0.982527`)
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
# Önerilen (INT8-Full 1.21 GB & INT4 643 MB):
hf download meminksr/meminksr-Bilge-embedding-1B-ONNX-Full --local-dir ./meminksr-Bilge-embedding-1B-ONNX-Full

# Veya FP32 & Klasik INT8 sürümü:
hf download meminksr/meminksr-Bilge-embedding-1B-ONNX --local-dir ./meminksr-Bilge-embedding-1B-ONNX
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

### 4. Docker ile Çalıştırma (PyTorch'suz Minimal İmaj)

PyTorch kurmadan sadece `onnxruntime`, `tokenizers` ve `numpy` içeren hafif konteyneri derleyin ve Hugging Face'ten indirdiğiniz model klasörünü `/models` dizinine bağlayarak çalıştırın:

```bash
docker build -t bilge-embedding-1b-onnx .

# Doğrulama / smoke test (varsayılan: onnx/model_int8.onnx)
docker run --rm -v /path/to/Bilge-embedding-1B-onnx:/models bilge-embedding-1b-onnx

# FP32 sürümle veya özel bir komutla çalıştırmak için:
docker run --rm -e MODEL_FILE=onnx/model.onnx -v /path/to/Bilge-embedding-1B-onnx:/models bilge-embedding-1b-onnx \
  python -c "import os; from bilge_onnx import BilgeOnnxEmbedder; e = BilgeOnnxEmbedder(os.environ['MODEL_DIR'], model_file=os.environ['MODEL_FILE']); print(e.encode_query(['Merhaba dünya']).shape)"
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

# 3. ONNX FP32 -> ONNX INT8 dinamik niceleme (sadece MatMul/Gemm)
python scripts/quantize_onnx.py --onnx-dir ./outputs/Bilge-embedding-1B-onnx/onnx

# 3b. Gelişmiş niceleme: Gömme tablosu dahil Tam INT8 (1210 MB) ve 4-bit MatMulNBits INT4 (643 MB)
python scripts/quantize_onnx_advanced.py --output-dir ./outputs/Bilge-embedding-1B-onnx --variant all

# 4. 167 örneklik Türkçe kalibrasyon kümesiyle int8_ranges.npy hesaplama
python scripts/calibrate_embeddings.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 5. Tüm sürümleri doğrulama ve sonuclar/benchmark_results.json üretme
python scripts/benchmark_optimized.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx --results-json ./sonuclar/benchmark_results.json

# 6. Aynı CPU donanımında izole süreçlerle p50/p95 gecikme, throughput ve Tepe RAM ölçümü
python scripts/benchmark_cpu.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 7. Standart TR-MTEB doğruluk testleri (STSb-TR Spearman ve TQuAD Retrieval)
python scripts/eval_stsb_tr.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx
python scripts/eval_retrieval_tr.py --dataset tquad --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 8. Rakip modellerle (multilingual-e5-large & BGE-M3) 5 TR-MTEB doğruluk ve izole CPU hız/RAM karşılaştırması
python scripts/eval_competitors.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx
python scripts/benchmark_competitors_cpu.py --output-dir ./outputs/Bilge-embedding-1B-onnx

# 9. Kalibrasyon boyutu / yüzdelik kırpma ve 2 aşamalı arama (k-Recall) eğrisi analizi
python scripts/analyze_vector_quantization.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 10. Uzun metin bozulması (512-4096 token) ve parçalama (chunking) stratejileri testi
python scripts/eval_long_context.py --base-model ./Bilge-embedding-1B-base --output-dir ./outputs/Bilge-embedding-1B-onnx

# 11. Tüm deney sonuçlarından yayın kalitesinde 4 grafik (assets/fig*.png) üretme
python scripts/plot_results.py --benchmarks-dir ./sonuclar --out-dir ./assets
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

### 4. Gelişmiş Niceleme Sürümleri (Gömme Tablosu Dahil INT8-Full & INT4 `MatMulNBits`)

| Sürüm | Nicelenen Katmanlar | Disk Boyutu | Sıkıştırma (vs FP32) | FP32 ile Kosinüs Uyumu | Argmax |
|---|---|---:|---:|---:|---:|
| `model.onnx` | Hiçbiri (FP32) | `4837.95 MB` | `1.00x` | `1.000000` | `[0, 2]` |
| `model_int8.onnx` | `MatMul` (8-bit) | `2054.33 MB` | `2.36x` | `0.987251` | `[0, 2]` |
| **`model_int8_full.onnx`** | **`MatMul` + `Gather` (8-bit)** | **`1210.58 MB`** | **`4.00x`** | **`0.986655`** | `[0, 2]` |
| **`model_int4.onnx`** | **`MatMul` + `Gather` (4-bit, `block_size=128`)** | **`643.40 MB`** | **`7.52x`** | **`0.982527`** | `[0, 2]` |

### 5. Adil CPU Performans Ölçümü (Aynı Donanım — `AMD Ryzen 7 6800H`, 8 Thread)

Tüm 5 sürüm birbirinden **izole alt süreçlerde** (`warmup=2`, `runs=5`) ölçülmüştür. Ham veriler [`sonuclar/cpu_performance.json`](sonuclar/cpu_performance.json) dosyasındadır.

| Sürüm (CPU — 8 Thread) | Disk Boyutu | Yükleme | Tepe RAM (Peak RSS) | `b=1, 64 tok` p50 / p95 | `b=1, 256 tok` p50 / p95 | `b=8, 256 tok` p50 (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **PyTorch FP32 (CPU)** | `2418.64 MB` | `4.98s` | `7261.8 MB` | `1096.5 / 1125.2 ms` | `1699.8 / 1795.1 ms` | `13999.2 ms` (`146 tok/s`) |
| **ONNX FP32 (CPU)** | `4837.95 MB` | `14.81s` | `4064.6 MB` | `392.7 / 405.2 ms` | `1507.5 / 1556.0 ms` | `12009.6 ms` (`171 tok/s`) |
| **ONNX INT8 (CPU)** | `2054.33 MB` | `3.53s` | `1353.7 MB` | `228.8 / 242.1 ms` | **`907.3 / 924.9 ms`** | `7330.1 ms` (`279 tok/s`) |
| **ONNX INT8-Full (CPU)** | `1210.58 MB` | `3.60s` | `1289.9 MB` | **`227.2 / 234.3 ms`** | `931.8 / 941.3 ms` | **`7269.8 ms` (`282 tok/s`)** |
| **ONNX INT4 (CPU)** | **`643.40 MB`** | **`1.95s`** | **`924.1 MB`** | `379.7 / 510.6 ms` | `1487.9 / 1808.5 ms` | `11763.3 ms` (`174 tok/s`) |

> **Önemli Sistem Bulgusu:** x86 CPU (AVX2) üzerinde embedding çıkarımı çoklu token işlediği için işlem ağırlıklıdır (*compute-bound*). Bu nedenle **`ONNX INT8-Full`** hız–bellek dengesinde en iyi sonuçları verirken (PyTorch CPU'ya göre **5.63x daha az RAM**, kısa sorguda **4.83x daha düşük gecikme**), **`ONNX INT4`** 4-bit paket açma (*dequantize*) maliyeti nedeniyle hızda INT8'in gerisinde kalmakta ancak **`924 MB` Tepe RAM** (**7.86x** tasarruf) ile en düşük bellek/disk ayak izini sunmaktadır.

![İzole CPU Performans Karşılaştırması](assets/fig1_cpu_performance.png)

### 6. Standart Türkçe Benchmark Sonuçları (TR-MTEB: `STSb-TR` & `TQuAD`)

Tüm 5 Bilge sürümü, standart **TR-MTEB** veri setlerinin tam test bölümleri üzerinde ölçülmüştür. Ham veriler [`sonuclar/stsb_tr_results.json`](sonuclar/stsb_tr_results.json) ve [`sonuclar/retrieval_tquad_results.json`](sonuclar/retrieval_tquad_results.json) dosyalarındadır.

#### `trmteb/stsb-tr` (1.379 Çift — Standart Spearman × 100)

| Sürüm | Süre | FP32 Vektör | INT8 Vektör (4x) | Binary Vektör (32x) |
|---|---:|---:|---:|---:|
| **PyTorch BF16 (GPU)** | `25.7s` | `84.05` | `85.02` | `84.36` |
| **ONNX FP32 (CPU)** | `522.7s` | `84.06` | `85.03` | `84.37` |
| **ONNX INT8 (CPU)** | `264.2s` | `83.52` | `84.52` | `83.83` |
| **ONNX INT8-Full (CPU)** | **`229.1s`** *(2.28x hızlı)* | `83.54` | `84.54` | `83.96` |
| **ONNX INT4 (CPU, 643 MB)** | `462.6s` | **`84.07`** | `84.83` | `84.33` |

#### `trmteb/tquad` (892 Sorgu / 275 Doküman — Standart Retrieval)

| Sürüm | Süre | nDCG@10 | MRR@10 | Recall@10 | INT8 Vektör nDCG@10 | Binary Vektör nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **PyTorch BF16 (GPU)** | `25.6s` | `85.81` | `82.16` | `97.20` | `87.21` | `85.99` |
| **ONNX FP32 (CPU)** | `940.0s` | `85.81` | `82.16` | `97.20` | `87.27` | `86.00` |
| **ONNX INT8 (CPU)** | `451.9s` | `85.57` | `81.80` | `97.42` | `87.21` | `85.70` |
| **ONNX INT8-Full (CPU)** | **`448.4s`** *(2.10x hızlı)* | **`85.78`** | `81.97` | **`97.76`** | `86.96` | `85.59` |
| **ONNX INT4 (CPU, 643 MB)** | `872.5s` | **`85.78`** | **`82.13`** | `97.20` | **`87.26`** | `85.53` |

> **Önemli Doğruluk Bulguları:** (1) `ONNX FP32` dönüşümü `TQuAD`'da `85.81/82.16/97.20` ile tamamen kayıpsızdır. (2) Gömme tablosunun 8-bit nicelenmesi (`INT8-Full`, `1210 MB`) eski `INT8` sürümünü (`2054 MB`) hem hızda hem doğrulukta geçmiştir. (3) Blok bazlı `ONNX INT4` (`643 MB`, 7.52x sıkıştırma) `STSb-TR`'de `84.07`, `TQuAD`'da `85.78` nDCG@10 ile sıfıra yakın doğruluk kaybı vermiştir. *(Not: Temel modelin ön-eğitim/karşılaştırmalı eğitim verisinin bu çeviri setleriyle olası örtüşme/sızıntı durumu harici olarak doğrulanmamıştır.)*

### 7. Rakip Model Karşılaştırması ve Final CPU Pareto Tablosu

`Bilge-embedding-1B`, aynı 5 standart **TR-MTEB** veri setinde (toplam 11.185 sorgu/çift, 10.295 Türkçe belge) ve aynı CPU donanımında (`AMD Ryzen 7 6800H`, 8 thread, izole alt süreçler) 560M parametreli çok dilli rakiplerle kıyaslanmıştır. Ham veriler [`sonuclar/competitors_trmteb_results.json`](sonuclar/competitors_trmteb_results.json) ve [`sonuclar/competitors_cpu_performance.json`](sonuclar/competitors_cpu_performance.json) dosyalarındadır.

#### 5 Standart TR-MTEB Veri Seti (Her Modele Kendi Resmi Prompt Kuralı ile)

| Model | Parametre | Boyut | `STSb-TR` *(Spearman)* | `TQuAD` *(nDCG@10)* | `SQuAD-TR` *(nDCG@10)* | `SciFact-TR` *(nDCG@10)* | `NFCorpus-TR` *(nDCG@10)* | **Retrieval Ort.** | **Genel Ort.** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Bilge-embedding-1B`** | `1.27B` | `2048` | **`84.06`** | `85.81` | `75.24` | **`65.48`** | **`29.75`** | `64.07` | **`74.07`** |
| **`multilingual-e5-large`** | `560M` | `1024` | `81.63` | `88.68` | **`79.12`** | `65.47` | `28.30` | **`65.39`** | `73.51` |
| **`BAAI/bge-m3`** | `568M` | `1024` | `79.60` | **`90.24`** | `76.67` | `59.63` | `28.26` | `63.70` | `71.65` |

#### Final Pareto Tablosu: Doğruluk × CPU Gecikme × Tepe RAM (`AMD Ryzen 7 6800H`, 8 Thread)

| Model / Sürüm | Disk | Tepe RAM (CPU) | `b=1, 64 tok` p50 | `b=8, 256 tok` (`tok/s`) | 8 Türkçe Cümle Token Sayısı | `STSb-TR` | Retrieval Ort. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bilge-1B PyTorch FP32 (CPU)** | `2419 MB` | `7262 MB` | `1096.5 ms` | `146 tok/s` | **`140`** | `84.06` | `64.07` |
| **Bilge-1B ONNX INT8-Full (CPU)** | `1211 MB` | **`1290 MB`** | **`227.2 ms`** | `282 tok/s` | **`140`** | `83.54` | ~`64.0` |
| **Bilge-1B ONNX INT4 (CPU)** | **`643 MB`** | **`924 MB`** | `379.7 ms` | `174 tok/s` | **`140`** | **`84.07`** | ~`64.0` |
| **multilingual-e5-large (PyTorch CPU)** | `2136 MB` | `2300 MB` | `286.1 ms` | **`546 tok/s`** | `199` *(+%42.1)* | `81.63` | **`65.39`** |
| **BAAI/bge-m3 (PyTorch CPU)** | `2166 MB` | `2255 MB` | **`225.5 ms`** | `522 tok/s` | `199` *(+%42.1)* | `79.60` | `63.70` |

> **"1B Parametreli Modeli CPU'da Çalıştırmaya Değer mi?" Özeti:** Ham PyTorch haliyle hayır (`7.26 GB RAM`, `1096 ms`). Ancak **`Bilge-1B ONNX INT8-Full` (`1290 MB RAM`, `227.2 ms`)**, yarı boyuttaki 560M rakiplerin PyTorch CPU sürümünden (**`2300 MB RAM`**, `286.1 ms`) **~1 GB daha az RAM** tüketip tekli canlı sorguda daha hızlı çalışmakta ve Türkçe tokenizer'ı ile aynı metni **%29.6 daha az token** ile işlemektedir. Canlı Türkçe STS, uzun uzmanlık belgeleri (>512 token) ve düşük RAM (<1.3 GB) ortamlarında `Bilge-1B ONNX INT8-Full` / `INT4` güçlü bir tercihtir; CPU'da büyük batch toplu indeksleme ve kısa ansiklopedik QA için 560M `multilingual-e5-large` daha yüksek throughput sunar.

![TR-MTEB Doğruluk Karşılaştırması ve CPU Pareto Sınırı](assets/fig2_pareto_trmteb.png)

### 8. Vektör Niceleme Derin Analizi: Kalibrasyon Boyutu & İki Aşamalı Arama Eğrisi

Veri sızıntısı olmadan (`tquad + squad-tr + nfcorpus-tr` kalibrasyon havuzu; hiç görülmemiş `STSb-TR` ve `SciFact-TR` 5.183 belge test setleri) yapılan deney sonuçları [`sonuclar/vector_quant_analysis.json`](sonuclar/vector_quant_analysis.json) dosyasındadır.

#### Kalibrasyon Boyutu ve Yüzdelik Kırpma (`FP32 Referans: STSb = 84.06, SciFact nDCG@10 = 65.48`)

| Kalibrasyon Kümesi | Yöntem | Ort. Aralık (`max-min`) | `STSb-TR` | `SciFact-TR` *(nDCG@10)* | `SciFact-TR` *(R@10)* |
|---|---|---:|---:|---:|---:|
| `167 örnek` *(5 prompt)* | `Min-Max (0–100%)` | `0.1043` | **`85.02`** | **`66.92`** | `78.92` |
| `N = 50` | `Min-Max` / `p0.5–99.5` | `0.0910` / `0.0871` | `84.90` / `84.89` | `66.47` / `66.42` | `79.09` / **`79.42`** |
| `N = 1000` | `Min-Max` / `p0.5–99.5` | `0.1307` / `0.1028` | `84.79` / `84.85` | `66.29` / `66.38` | `78.42` / `78.76` |
| `N = 5000` | `Min-Max (0–100%)` | `0.1475` | `84.81` | `66.28` | `78.76` |
| **`N = 5000`** | **`p0.5–99.5` *(kırpılmış)*** | **`0.1038`** | `84.83` | **`66.58`** | `79.09` |

#### İki Aşamalı Arama (`ubinary` Ön Eleme → `int8` / `fp32` Yeniden Puanlama, `SciFact-TR` 5.183 Belge)

| Strateji | Aday (`k`) | `nDCG@10` | FP32 Geri Kazanım | `Recall@10` |
|---|---:|---:|---:|---:|
| Tam `FP32` *(8192 B)* | `5183` | `65.48` | `100.0%` | `76.41` |
| Saf 1-Aşamalı `ubinary` *(256 B, 32x)* | `5183` | `62.80` | `95.9%` | `75.24` |
| 2-Aşamalı `ubinary → int8` | `k = 10` | `65.26` | `99.7%` | `75.24` |
| 2-Aşamalı `ubinary → int8` | **`k = 20`** *(%0.39)* | `65.67` | **`100.3%`** | `76.19` |
| 2-Aşamalı `ubinary → int8` | **`k = 50`** *(%0.96 — doyum)* | **`65.75`** | **`100.4%`** | **`76.52`** |
| 2-Aşamalı `ubinary → fp32` | `k = 20` / `k = 100` | `65.55` / `65.49` | `100.1%` / `100.0%` | `76.58` / `76.41` |

![Vektör Niceleme Kalibrasyon Boyutu ve İki Aşamalı Arama Eğrisi](assets/fig3_vector_quant_twostage.png)

### 9. Uzun Metin Bozulması (512–4096 Token) ve Parçalama (Chunking) Stratejileri

Modelin `2048` token eğitim sınırının ötesindeki davranışını ve parçalama yöntemlerini ölçmek için TQuAD + SQuAD-TR paragraflarından gerçekçi uzun Türkçe belgeler oluşturulmuştur. Ham veriler [`sonuclar/long_context_results.json`](sonuclar/long_context_results.json) dosyasındadır.

#### Doğrudan Kodlama Uzunluk Bozulma Eğrisi (Hedef Paragraf ~%75 Derinlikte, 60 Belge)

| Belge Uzunluğu (Token) | `nDCG@10` | `MRR@10` | `Recall@1` | `Recall@10` | Kodlama Süresi (GPU) |
|---|---:|---:|---:|---:|---:|
| `512` token | **`75.05`** | `70.80` | `61.67` | `88.33` | `3.32s` |
| `1024` token | `55.67` | `49.25` | `40.00` | `76.67` | `6.57s` |
| `2048` token *(eğitim sınırı)* | `28.54` | `24.60` | `18.33` | `41.67` | `14.55s` |
| `4096` token *(sınır ötesi)* | `13.79` | `10.41` | `5.00` | `25.00` | `32.08s` |

#### ~4.000 Token'lık Uzun Türkçe Belgelerde Strateji Karşılaştırması (Ort. 3.972 Token, 60 Belge: Baş / Orta / Son)

| Strateji | Genel `nDCG@10` | Başta (~%8) | Ortada (~%62) | Sonda (~%90) | Genel `Recall@10` | Süre (GPU) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `trunc_2048` *(2048'de kırp)* | `27.06` | `59.68` | `13.51` | `8.00` | `45.00` | `15.05s` | `2572 MB` |
| `direct_4096` *(Tek parça 4096)* | `33.73` | `43.51` | `20.40` | `37.29` | `58.33` | `31.23s` | `2732 MB` |
| `chunk1024_mean` *(1024 + Ort.)* | `27.74` | `13.40` | `34.49` | `35.32` | `46.67` | `29.56s` | `2708 MB` |
| `chunk512_mean` *(512 + Ort.)* | `41.26` | `41.33` | `45.96` | `36.49` | `60.00` | `27.91s` | `2705 MB` |
| `chunk1024_max` *(1024 + Max)* | `52.53` | `47.43` | `53.85` | `56.31` | `71.67` | `29.56s` | `2708 MB` |
| **`chunk512_max` *(512, ov=64 + Max)*** | **`82.02`** | **`75.83`** | **`87.41`** | **`82.83`** | **`96.67`** | **`27.91s`** | **`2705 MB`** |

> **Uzun Metin Bulgusu:** Mean Pooling kaynaklı vektör seyrelmesi ve *Lost in the Middle* etkisi nedeniyle uzun belgeleri tek vektörle kodlamak (`direct_4096: 33.73`) veya kırpmak (`trunc_2048: 27.06`) ciddi kayıp oluşturur. **`512` token / `64` overlap + Max-Score (`82.02` nDCG@10, `%96.67` Recall@10)** hem orta/son konumlardaki kaybı tamamen ortadan kaldırır hem de karesel dikkat maliyeti nedeniyle tek parça 4096 kodlamadan daha hızlı (`27.91s` vs `31.23s`) çalışır.

![Uzun Metin Bozulması ve Parçalama Stratejileri](assets/fig4_long_context_chunking.png)

---

## Lisans ve Marka Bildirimi

- **Kaynak Kodlar:** Bu depodaki dönüştürme, niceleme, kalibrasyon, benchmark ve çıkarım betikleri **Apache License 2.0** ([`LICENSE`](LICENSE)) ile lisanslanmıştır.
- **Model Ağırlıkları:** Temel [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) modeli ve bu betiklerle üretilen ONNX ağırlıkları **TÜBİTAK Bilge Community License Agreement (`bilge-community-1.0`)** lisansına tabidir ([bilge.gov.tr/license](https://bilge.gov.tr/license)). Türev modellerin adlandırılmasında ve dağıtımında TÜBİTAK BİLGEM marka/isimlendirme kurallarına ve [`NOTICE`](NOTICE) bildirimine uyulmalıdır.

---

