import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


CALIBRATION_DOCUMENTS = [
    # Sağlık / Tıp
    "Mevsimsel grip aşısının her yıl sonbaharda yenilenmesi önerilir çünkü virüs suşları sürekli mutasyona uğrar.",
    "Hipertansiyon hastalarının günlük tuz tüketimini beş gramın altında tutmaları ve düzenli yürüyüş yapmaları tavsiye edilir.",
    "Tip 2 diyabet tedavisinde dengeli beslenme, düzenli egzersiz ve kan şekeri takibi temel adımlardır.",
    "D vitamini eksikliği kemik yoğunluğunda azalmaya, kas güçsüzlüğüne ve bağışıklık sisteminin zayıflamasına yol açabilir.",
    "Tetanoz aşısının koruyucu etkisi yaklaşık on yıl sürer ve sonrasında hatırlatma dozu yapılması gerekir.",
    "Kolesterol düzeyini dengelemek için trans yağlardan kaçınmak ve lif oranı yüksek sebze ve tahıllar tüketmek önemlidir.",
    "Uyku apnesi tedavi edilmediğinde gündüz aşırı yorgunluğa ve kalp-damar hastalıkları riskinde artışa neden olabilir.",
    "Antibiyotiklerin doktor reçetesi olmadan kullanılması bakteriyel direnç gelişimini hızlandırır.",
    "Demir eksikliği anemisi halsizlik, solgunluk, baş dönmesi ve konsantrasyon güçlüğü gibi belirtilerle kendini gösterir.",
    "Düzenli diş fırçalama ve diş ipi kullanımı diş eti iltihaplarını ve çürük oluşumunu büyük ölçüde önler.",
    "Migren ataklarını tetikleyen unsurlar arasında stres, düzensiz uyku, parlak ışık ve bazı gıdalar yer alır.",
    "Fizik tedavi uygulamaları bel ve boyun fıtığı hastalarında ağrının azaltılmasına ve hareket kabiliyetinin artmasına yardımcı olur.",
    # Hukuk / Mevzuat
    "İş sözleşmesi, işçinin bağımlı olarak iş görmeyi ve işverenin de ücret ödemeyi üstlendiği hukuki sözleşmedir.",
    "İş Kanunu uyarınca yıllık ücretli izin süresi, hizmet süresi bir yıldan beş yıla kadar olan çalışanlar için on dört günden az olamaz.",
    "Fazla çalışma süresinin toplamı bir takvim yılında iki yüz yetmiş saatten fazla olamaz.",
    "İşveren, işçinin ahlak ve iyi niyet kurallarına aykırı davranışı halinde iş sözleşmesini haklı nedenle derhal feshedebilir.",
    "Kira sözleşmesinde kiracı, konutu sözleşme amacına uygun olarak özenle kullanmak ve kira bedelini zamanında ödemekle yükümlüdür.",
    "Tüketici Hakem Heyetine yapılan başvurular belirli parasal sınırlar dahilinde bağlayıcı karar niteliği taşır.",
    "Kişisel Verilerin Korunması Kanunu gereğince açık rıza alınmadan özel nitelikli kişisel veriler işlenemez.",
    "Anonim şirketlerde yönetim kurulu en az bir üyeden oluşur ve şirketi temsil ile idare yetkisine sahiptir.",
    "Trafik kazalarından doğan maddi ve manevi tazminat davalarında zamanaşımı süresi ilgili kanun hükümlerine göre belirlenir.",
    "Miras hukukunda saklı paylı mirasçıların hakları vasiyetname ile dahi ortadan kaldırılamaz.",
    "Patent başvurusu, buluşun yeni olması, buluş basamağı içermesi ve sanayiye uygulanabilir olması şartlarını taşımalıdır.",
    "İdare mahkemelerinde açılan iptal davalarında yürütmenin durdurulması kararı için telafisi güç zarar şartı aranır.",
    # Ekonomi / Finans
    "Türkiye Cumhuriyet Merkez Bankası politika faizini enflasyon görünümüne bağlı olarak belirlemektedir.",
    "Borsa İstanbul endeksi bankacılık ve sanayi hisselerindeki alımlarla günü yüzde iki artışla tamamladı.",
    "Enflasyon oranlarındaki yükseliş hanehalkının satın alma gücünü doğrudan etkileyen temel makroekonomik göstergelerden biridir.",
    "Tahvil getirilerindeki artış sabit getirili yatırım araçlarına olan ilgiyi yükseltti.",
    "Döviz kurlarındaki dalgalanmalar ithalat maliyetleri üzerinden üretici fiyat endeksine yansımaktadır.",
    "Kurumsal yatırımcılar portföy riskini azaltmak amacıyla varlıklarını farklı sektör ve enstrümanlara dağıtır.",
    "Katılım bankacılığı faizsiz finans ilkeleri çerçevesinde kar-zarar ortaklığına dayalı ürünler sunar.",
    "Kredi notunun yükselmesi şirketlerin uluslararası piyasalardan daha düşük maliyetle borçlanmasını sağlar.",
    "Dijital bankacılık uygulamaları sayesinde para transferi ve fatura ödeme işlemleri saniyeler içinde tamamlanmaktadır.",
    "Cari açığın daralmasında ihracat gelirlerindeki artış ve turizm döviz girdileri belirleyici rol oynar.",
    "Serbest piyasa koşullarında arz ve talep dengesi mal ve hizmet fiyatlarını belirler.",
    "Kısa vadeli likidite yönetimi işletmelerin nakit akışını kesintisiz sürdürebilmesi için kritik öneme sahiptir.",
    # Teknoloji / Yapay Zeka / Yazılım
    "Büyük dil modelleri dikkat mekanizması sayesinde uzun metinlerdeki bağlamsal ilişkileri yüksek doğrulukla yakalayabilir.",
    "Vektör veritabanları yüksek boyutlu gömme vektörleri üzerinde hızlı en yakın komşu araması yapmayı sağlar.",
    "ONNX Runtime ile yapılan INT8 dinamik niceleme, model boyutunu küçültürken işlemci üzerindeki çıkarım hızını artırır.",
    "Python dilinde liste üreteçleri döngülere kıyasla daha okunaklı ve çoğu zaman daha hızlı kod yazmayı mümkün kılar.",
    "Docker konteynerleri uygulamaların tüm bağımlılıklarıyla birlikte farklı ortamlarda tutarlı çalışmasını garanti eder.",
    "REST API tasarımında durum kodlarının doğru kullanımı istemci ve sunucu arasındaki hata yönetimini kolaylaştırır.",
    "Git sürüm kontrol sisteminde dallanma stratejileri ekip içi paralel geliştirmeyi güvenli hale getirir.",
    "SQL sorgularında uygun indekslerin tanımlanması milyonlarca satırlık tablolarda arama süresini milisaniyelere indirir.",
    "Asenkron programlama ağ istekleri gibi girdi-çıktı yoğun işlemlerde sunucu verimliliğini önemli ölçüde yükseltir.",
    "Kuantum bilgisayarlar süperpozisyon ve dolanıklık ilkelerini kullanarak belirli optimizasyon problemlerini hızlandırabilir.",
    "Siber güvenlikte çok faktörlü kimlik doğrulama yetkisiz erişim girişimlerine karşı güçlü bir koruma katmanı sunar.",
    "Mikroservis mimarisi büyük uygulamaların bağımsız geliştirilebilir ve ölçeklenebilir küçük parçalara ayrılmasını sağlar.",
    # Bilim / Mühendislik / Çevre
    "Fotosentez sürecinde bitkiler güneş ışığını kullanarak karbondioksit ve sudan glikoz ve oksijen üretir.",
    "Güneş panelleri fotovoltaik etki prensibiyle güneş enerjisini doğrudan elektrik enerjisine dönüştürür.",
    "Atmosferdeki sera gazlarının artışı küresel ortalama sıcaklıkların yükselmesine ve iklim değişikliğine yol açmaktadır.",
    "Lityum iyon piller yüksek enerji yoğunluğu nedeniyle elektrikli araçlarda ve taşınabilir elektroniklerde yaygın kullanılır.",
    "Rüzgar türbinleri hava akımlarının kinetik enerjisini mekanik enerjiye ve ardından elektrik enerjisine çevirir.",
    "Deprem erken uyarı sistemleri birincil dalgaları algılayarak yıkıcı ikincil dalgalar ulaşmadan saniyeler önce sinyal gönderir.",
    "Nanoteknoloji malzemelerin atomik ve moleküler ölçekte işlenmesiyle yeni fiziksel özellikler elde edilmesini sağlar.",
    "Biyoçeşitliliğin korunması ekosistemlerin doğal dengesini sürdürebilmesi açısından hayati önem taşır.",
    "Su arıtma tesislerinde koagülasyon, filtrasyon ve dezenfeksiyon aşamalarıyla içme suyu standartlara uygun hale getirilir.",
    "Uzay teleskopları atmosferik bozulmalardan etkilenmeden uzak galaksilerden gelen kızılötesi ışığı gözlemleyebilir.",
    # E-Ticaret / Müşteri Hizmetleri
    "Kredi kartımın şifresini unuttum, mobil uygulama üzerinden nasıl yenileyebilirim?",
    "Üç gün önce verdiğim sipariş hâlâ kargoya verilmedi, teslimat tarihini öğrenebilir miyim?",
    "Satın aldığım ürünü on dört gün içinde iade etmek istiyorum, iade kodu nasıl oluşturulur?",
    "Fatura adresimi kurumsal bilgilerimle güncellemek için müşteri temsilcisine bağlanmak istiyorum.",
    "Kampanya indirim kuponum ödeme adımında geçersiz uyarısı veriyor, sebebi ne olabilir?",
    "Garanti kapsamındaki cihazımın yetkili servis kaydını online olarak nasıl açabilirim?",
    "Siparişimdeki kırık ürün için değişim talebi oluşturdum, kurye adresten ne zaman teslim alır?",
    "Aylık abonelik paketimi iptal ettiğimde kalan dönem boyunca hizmetten yararlanmaya devam edebilir miyim?",
    # Spor / Kültür / Tarih / Eğitim
    "A Milli Futbol Takımı hazırlık karşılaşmasında rakibini üç birlik skorla mağlup etti.",
    "Basketbol Süper Ligi play-off çeyrek final eşleşmeleri hafta sonu oynanacak maçlarla başlayacak.",
    "Milli yüzücü iki yüz metre kelebek finalinde Türkiye rekorunu kırarak altın madalya kazandı.",
    "Anadolu uygarlıklarından Hititler başkenti Hattuşa'da çivi yazılı tablet arşivleri bırakmıştır.",
    "Osmanlı mimarisinin başyapıtlarından Süleymaniye Camii Mimar Sinan tarafından İstanbul'da inşa edilmiştir.",
    "Cumhuriyetin ilk yıllarında okuma yazma seferberliği kapsamında Millet Mektepleri açılmıştır.",
    "Üniversite öğrencileri için düzenlenen yapay zeka yarışmasında en iyi proje ödülü açık kaynaklı Türkçe modele verildi.",
    "Yabancı dil öğreniminde düzenli dinleme pratiği ve kelime tekrarı kalıcı öğrenmeyi destekler.",
    "Kütüphane arşivlerinin dijitalleştirilmesi nadir eserlerin araştırmacılar tarafından uzaktan incelenmesini kolaylaştırır.",
    "İyi bir teknik dokümantasyon hem kurulum adımlarını hem de olası hata senaryolarını açık biçimde anlatmalıdır.",
    # Kod / Teknik Parçalar (ikincil destek alanı)
    "def cosine_similarity(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))",
    "SELECT customer_id, SUM(amount) FROM orders WHERE created_at >= '2026-01-01' GROUP BY customer_id;",
    "kubectl get pods --namespace production | findstr CrashLoopBackOff",
    "git rebase -i HEAD~3 komutu ile son üç commit mesajı temizlenebilir.",
]

CALIBRATION_QUERIES = [
    "Grip aşısı kaç ayda bir tekrar edilmelidir?",
    "Tansiyon hastaları beslenmesinde nelere dikkat etmeli?",
    "İşçinin yıllık izin hakkı kıdeme göre nasıl hesaplanır?",
    "Yıllık fazla mesai sınırı kaç saattir?",
    "Merkez Bankası faiz kararları enflasyonu nasıl etkiler?",
    "Vektör arama sistemlerinde INT8 niceleme ne kadar bellek tasarrufu sağlar?",
    "PostgreSQL sorgularını hızlandırmak için hangi indeks türleri kullanılır?",
    "Kredi kartı şifresi sıfırlama adımları nelerdir?",
    "Kargoya verilmeyen sipariş için iptal veya bilgi alma süreci nasıl işler?",
    "Süleymaniye Camii hangi yüzyılda ve kim tarafından yapılmıştır?",
    "Elektrikli araçlarda neden lityum iyon bataryalar tercih edilir?",
    "KVKK kapsamında açık rıza olmadan veri işlemek mümkün müdür?",
    "Tip 2 diyabetten korunmak için günlük yaşamda ne yapılabilir?",
    "Docker ile sanal makine arasındaki temel farklar nelerdir?",
    "Güneş enerjisi panelleri elektrik üretimini hangi fiziksel prensiple gerçekleştirir?",
    "Tüketici hakem heyetine nasıl başvuru yapılır?",
    "Borsada portföy çeşitlendirmesi neden önemlidir?",
    "Asenkron Python fonksiyonları hangi senaryolarda performans kazandırır?",
    "Deprem erken uyarı sistemleri nasıl çalışır?",
    "Antibiyotik direnci neden tehlikelidir?",
]

CALIBRATION_STS_AND_CLASSIFICATION = [
    "Yarınki yönetim kurulu toplantısı ileri bir tarihe ertelendi.",
    "Planlanan görüşme yarın gerçekleştirilemeyecek.",
    "Müşteri hesabına giriş yapamıyor ve şifre sıfırlama bağlantısı ulaşmıyor.",
    "Uygulamaya oturum açarken hata alıyorum, yeni şifre maili gelmedi.",
    "Ekonomi yönetimi yeni yıl için büyüme tahminini güncelledi.",
    "Savunma sanayisinde yerli insansız hava aracı test uçuşunu tamamladı.",
    "Bulut bilişim maliyetlerini düşürmek için otomatik ölçeklendirme politikaları tanımlandı.",
    "Yeni nesil tarım teknolojileri sulama suyundan yüzde kırk tasarruf sağlıyor.",
    "Şehir içi toplu taşımada elektrikli otobüs filosu genişletildi.",
    "Havayolu şirketi yaz sezonunda Avrupa şehirlerine ek seferler koydu.",
]


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Compute Turkish INT8 embedding calibration ranges.")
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
        help="Target ONNX package directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    root_dir = args.base_model.resolve()
    calib_dir = args.output_dir.resolve() / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    model_kwargs = {"dtype": torch.bfloat16, "local_files_only": True} if use_cuda else {"local_files_only": True}

    print(f"Loading local SentenceTransformer from {root_dir} (cuda={use_cuda})...")
    model = SentenceTransformer(
        str(root_dir),
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        processor_kwargs={"local_files_only": True},
    )

    doc_texts = CALIBRATION_DOCUMENTS
    # Add short-clause slices from documents to broaden length distribution (short + medium sentences)
    short_clauses = [
        part.strip() + "."
        for doc in CALIBRATION_DOCUMENTS[:40]
        for part in doc.split(",")[:1]
        if len(part.strip()) > 20
    ]
    all_docs = doc_texts + short_clauses

    print(f"Encoding {len(all_docs)} documents, {len(CALIBRATION_QUERIES)} queries, "
          f"{len(CALIBRATION_STS_AND_CLASSIFICATION)} STS/classification samples...")

    emb_docs = model.encode_document(all_docs, batch_size=16, convert_to_numpy=True)
    emb_queries = model.encode_query(CALIBRATION_QUERIES, batch_size=16, convert_to_numpy=True)
    emb_sts = model.encode(CALIBRATION_STS_AND_CLASSIFICATION, prompt_name="sts", batch_size=16, convert_to_numpy=True)
    emb_cls = model.encode(CALIBRATION_STS_AND_CLASSIFICATION, prompt_name="classification", batch_size=16, convert_to_numpy=True)
    emb_clu = model.encode(CALIBRATION_STS_AND_CLASSIFICATION, prompt_name="clustering", batch_size=16, convert_to_numpy=True)

    all_embs = np.vstack([emb_docs, emb_queries, emb_sts, emb_cls, emb_clu]).astype(np.float32)
    ranges = np.vstack((np.min(all_embs, axis=0), np.max(all_embs, axis=0))).astype(np.float32)

    ranges_path = calib_dir / "int8_ranges.npy"
    np.save(ranges_path, ranges)

    meta = {
        "num_samples": int(all_embs.shape[0]),
        "embedding_dim": int(all_embs.shape[1]),
        "ranges_shape": list(ranges.shape),
        "global_min": float(ranges[0].min()),
        "global_max": float(ranges[1].max()),
        "mean_dim_range": float((ranges[1] - ranges[0]).mean()),
        "mean_dim_std": float(all_embs.std(axis=0).mean()),
        "prompt_mix": {
            "document": len(all_docs),
            "query": len(CALIBRATION_QUERIES),
            "sts": len(CALIBRATION_STS_AND_CLASSIFICATION),
            "classification": len(CALIBRATION_STS_AND_CLASSIFICATION),
            "clustering": len(CALIBRATION_STS_AND_CLASSIFICATION),
        },
    }
    meta_path = calib_dir / "calibration_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved calibration ranges to {ranges_path} with shape={ranges.shape}")
    print(f"Calibration metadata: {json.dumps(meta, ensure_ascii=False)}")
    print(f"Calibration finished in {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
