# MotifLab

**Hybrid DNA Motif Discovery Using Custom Transformer-Guided Gibbs Sampling**

Bioinformatics dersi, bireysel proje (Group 18).

## Projenin amacı

DNA dizilerinde transkripsiyon faktörlerinin bağlandığı kısa örüntüleri (motifleri) bulmak. Projede klasik motif keşif algoritmaları uygulanıyor ve özel bir Transformer ile birleştirilerek Gibbs Sampling'in başlangıç seçimi ve yakınsaması inceleniyor.

## Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Küçük bir DNA grubu üzerinde bütün algoritmaları denemek için:

```bash
python main.py
```

Belirli bir algoritmayı incelemek için:

```bash
python main.py --method M3 --tf MAX
python main.py --method M6 --tf CTCF
python main.py --method M6 --tf CTCF --beta 0  # M6a: sadece başlangıç
```

Bu örnekler validation grubundan küçük bir DNA örneklemi kullanır. Tam deney sonuçları `results/` klasöründedir.

Arayüz ve testler:

```bash
streamlit run app.py
pytest -q
```

## Dosya düzeni

```text
MotifLab_Teslim/
├── main.py        # Terminal demosu
├── app.py         # Streamlit arayüzü
├── src/
│   ├── classical/ # K-mer, PWM, Gibbs, EM
│   ├── models/    # Transformer ve attention
│   ├── hybrid/    # M6 ve M7
│   ├── discovery.py
│   └── ...        # Veri, eğitim ve değerlendirme
├── ui/            # Arayüz ekranları
├── scripts/       # Veri hazırlama, eğitim ve deneyler
├── data/          # Sentetik DNA, JASPAR ve ENCODE
├── checkpoints/   # Eğitilmiş final Transformer
├── results/       # Raporlanan deney sonuçları
├── tests/         # Otomatik testler
└── submission/    # Rapor, sunum ve çalışma rehberi
```

Kodları main.py veya app.py ile takip etmeye başlayabilirsin. İkisi de src/discovery.py içindeki discover_motif fonksiyonuna ulaşır.

Final modelin ağırlıkları checkpoints/M5_V10_D3_BIO/transformer_best.pt dosyasında bulunur. Klasör adı, deney kayıtlarındaki model kimliğiyle aynıdır.

## Algoritmalar

| Model | Yöntem | Kaynak kod |
|---|---|---|
| M1 | K-mer analizi | [kmer.py](src/classical/kmer.py) |
| M2 | Position Weight Matrix | [pwm.py](src/classical/pwm.py) |
| M3 | Gibbs Sampling | [gibbs.py](src/classical/gibbs.py) |
| M4 | Expectation-Maximization | [em.py](src/classical/em.py) |
| M5 | Custom Transformer | [transformer.py](src/models/transformer.py) |
| M6 | Transformer-guided Gibbs | [transformer_guided_gibbs.py](src/hybrid/transformer_guided_gibbs.py) |
| M7 | Adaptive guided Gibbs | [adaptive_gibbs.py](src/hybrid/adaptive_gibbs.py) |

M6a, Transformer'ın ürettiği konum olasılıklarıyla Gibbs Sampling'i başlatır. M6b bu olasılıkları örnekleme skorlarına da ekler. M7 aynı Gibbs döngüsünde rehberlik ağırlığını güven skoruna göre değiştirir.

## Temel deney sonuçları

Bağımsız sentetik testte motif profilleri eğitim grubundan çıkarılır, tespit eşikleri validation verisinde belirlenir ve ayrı test dizileri değerlendirilir.

| Yöntem | Base-level F1 | Exact start | Negatif false positive |
|---|---:|---:|---:|
| Reference PWM | 0.7453 | %71.11 | %19.26 |
| Standard Gibbs | 0.2547 | %0.00 | %79.63 |
| EM | 0.5488 | %5.28 | %44.44 |
| Transformer | 0.6214 | %72.50 | %66.30 |
| M6a | 0.7221 | %71.39 | %26.30 |
| M6b | 0.7356 | %72.50 | %22.59 |
| M7 | 0.7356 | %72.50 | %22.59 |
| MEME | 0.6896 | %50.83 | %31.48 |
| STREME | 0.6289 | %19.72 | %35.56 |

Eğitimde kullanılan MAX, CTCF ve REST için M6b'nin F1 avantajı Transformer'a göre yaklaşık 0.114'tür. 2.000 bootstrap örneklemesinde %95 güven aralığı [0.082, 0.147] olarak hesaplanmıştır. Yeni TF'lerde genelleme sınırlıdır. M7 ile M6b bağımsız testte aynı sonucu vermiştir. Gerçek ENCODE verisinde JASPAR profil benzerliği ve summit yakınlığı değerlendirilir.

Ayrıntılar [27 sayfalık İngilizce teknik raporda](submission/MotifLab_Gazi_Report_EN_FINAL.pdf) yer alır.

## Deney ve eğitim komutları

```bash
python scripts/experiments/run_final_benchmark.py
python scripts/experiments/run_independent_benchmark.py
python scripts/training/train_transformer.py
```

Eğitim komutu yeni ağırlıkları checkpoints/retrained klasörüne yazar. Kayıtlı deneyler final modelin ağırlıklarını kullanır. Diğer deneylerin komutları scripts/README.md içinde yer alır.
