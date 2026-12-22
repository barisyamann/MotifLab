# CENG461 — MotifLab sunum ve sözlü sınav hazırlığı

**W14 — 25 Aralık 2026 · Group 18**

**Prova rotası:** Motifi göster → pencereleri karşılaştır → modele başlangıç sordur → iki deneyi açıkla → canlı örneği göster.
  
18 slayt için hedef süre 11–13 dakika. İlk üç slayta 2 dakika, yöntemlere 5 dakika, ölçüm ve sonuçlara 2–3 dakika, canlı demo ve kapanışa 2–3 dakika ayır. PowerPoint Sunucu Görünümü’nde her slaytın Türkçe işareti ve kısa İngilizce anlatımı var. Prova ederken önce yalnızca renkli örneğe bakarak anlatmayı dene.

- **1.** Renkli altı harfi göster.
- **2.** Üç dizide renkli bölgeyi göster.
- **3.** Sentetik diziden gerçek DNA’ya geç.
- **4.** Soldaki üç pencereyi sırayla göster.
- **5.** İlk ve son satırın eşit skorunu göster.
- **6.** İki uzun çubuğu ve seçilen son pencereyi göster.
- **7.** İlk ve son C harfini işaret et.
- **8.** Kutuları soldan sağa izle.
- **9.** G çubuğunu göster.
- **10.** İki renkli pencerenin yerini karşılaştır.
- **11.** Önce iki eşit PWM ağırlığını, sonra yüzde 80 çubuğunu göster.
- **12.** 98/2 ile 55/45 çiftlerini göster.
- **13.** Mor ve turkuaz bölgenin başlangıçlarını işaret et.
- **14.** 1 ve 291 sayılarını göster.
- **15.** Sağdaki iki çubuğu göster.
- **16.** Sağdaki FOXA1 satırını göster.
- **17.** MAX seç. Aynı grupta önce Gibbs, sonra hibriti çalıştır.
- **18.** Başlangıç fikrine geri dön ve tek bir gelecek adımını söyle.

## Canlı demo provası

1. Sunumdan önce terminalde proje klasöründe `source .venv/bin/activate` ve `streamlit run app.py` komutlarını çalıştır. Tarayıcıda uygulamayı aç.
2. Motif keşfi sekmesinde Sentetik test, MAX, 6 bp ve 24 dizi seç. İlk olarak M3 seçip çalıştır. Konsensüsü, tahmin edilen aralığı ve F1'i göster.
3. Aynı DNA grubunda M6a veya M6b'yi çalıştır. Sonucun gerçekten ekranda üretilmesini bekle. Eşleşme filtresinden önce tam eşleşme, sonra örtüşmeyen bir örnek seç. Turkuaz tahmini ve mor gerçek aralığı göster. Yüksek profil benzerliğinin her dizide doğru konumu garanti etmediğini açıkla. M6a'nın başlangıç konumlarından, M6b'nin örnekleme skorlarından yararlandığını belirt.
4. Deney sonuçları sekmesini aç. Bağımsız motif tespiti tablosunda tam test skorlarını göster. Canlı küçük örnek grubunun skoruyla tam benchmark'ı karıştırma.
5. Tarayıcı sorunu olursa hazır terminal komutu: `python main.py --method M6 --tf MAX` . Sunumdaki kayıtlı grafiklerle karşılaştırmayı tamamla.

## Bilmen gereken soru-cevaplar

### Biyoloji ve veri

**1. DNA motifi nedir?**

Kısa, biyolojik işlevle ilişkili ve değişken örnekleri bulunan bir nükleotid örüntüsüdür. TF motiflerinde her pozisyonun baz tercihi bir olasılık matrisiyle gösterilebilir.

**2. Transcription factor ve TFBS nedir?**

TF, belirli DNA bölgelerine bağlanarak gen ekspresyonunun düzenlenmesinde rol oynayan proteindir. TFBS, bu bağlanmayla ilişkili DNA bölgesidir.

**3. JASPAR ve ENCODE farklı hangi bilgiyi sağlar?**

JASPAR, TF bağlanma tercihlerinin pozisyon frekans matrislerini sağlar. ENCODE ChIP-seq dosyaları deneysel bağlanma zenginleşmesini gösterir. Sentetik eğitim örnekleri JASPAR profillerinden; gerçek biyolojik değerlendirme ENCODE genom bölgelerinden üretilir.

**4. Neden sentetik DNA kullanıyorsun?**

Motifin başlangıç konumu, genişliği, mutasyonu ve gerçek maskesi üretim sırasında bilinir. Bu sayede kesin lokalizasyon metrikleri hesaplanabilir. Gerçek ChIP-seq peak summit kesin motif başlangıcı etiketi değildir.

**5. Reverse complement neden var?**

DNA zincirleri ters yönlü ve tamamlayıcıdır. A↔T, C↔G. Dizinin ters tamamlayıcısını alınca [s,e) aralığı [L−e,L−s) olur. Model iki yönün logitlerini uygun koordinatlarda ortalar; klasik taramalar iki yönü inceleyebilir.

**6. Data leakage kontrolü nasıl yapıldı?**

Train, validation ve test ayrı tutuldu. Nihai 30K eğitim seti yeniden üretildi ve checkpoint içindeki tensor hash ile eşleşti. Validation ve test ile exact/RC örtüşme sıfır. Bağımsız testte PWM eğitim grubunda çıkarılır, eşik validation üzerinde seçilir ve testte dondurulmuş halde kullanılır.

### Klasik algoritmalar

**7. Bir 128 bp dizide 6-mer pencere sayısı kaçtır?**

128−6+1=123. K-mer sayımı gözlenen pencereleri sözlükte tutar; tüm 4^k uzayını oluşturmaz.

**8. PFM, PPM ve PWM farkı?**

PFM sütunlardaki baz sayımları, PPM normalize edilmiş olasılıklar, PWM ise arka plan olasılığına göre log₂-odds skorudur. PWM(b,j)=log₂(PPM(b,j)/B(b)). Bir pencere skoru ilgili sütunların toplamıdır.

**9. Pseudocount neyi çözer?**

Sıfır gözlemden kaynaklanan sıfır olasılıkları engeller. P(b,j)=(C(b,j)+α)/(Σ C+4α). α=1 Gibbs deneylerinde kullanılmıştır.

**10. Gibbs Sampling adımları neler?**

Her diziden başlangıç penceresi seç; bir diziyi çıkar; diğerleriyle PFM/PPM/PWM hesapla; bütün adayları skorla; base-2 normalize edilmiş dağılımdan yeni konum örnekle; PFM'yi güncelle. En yüksek PWM amaç skoruna sahip hizalamayı sakla.

**11. Neden en iyi konumu direkt seçmiyorsun?**

Gibbs olasılıksal örnekleme yapar. Alternatif konumları araştırabilme şansı vardır. Büyük olasılıklı adayların seçilme ihtimali daha yüksektir.

**12. EM ile Gibbs farkı?**

EM bütün aday konumlar için soft responsibilities hesaplar, ardından ağırlıklı PFM oluşturur. Gibbs her adımda bir konum örnekler ve günceller. İki yöntemde de lokal optimum ve initialization etkisi olabilir.

**13. Iteration, sweep ve restart ne demek?**

Iteration bir dizi konumu güncellemesidir. Sweep N adet güncellemedir. Restart bağımsız yeni başlangıçtır. Orijinal benchmark 120 pozitif/TF, 600 iteration ve 3 restart kullanır, yani restart başına 5 sweep.

### Transformer ve hibrit yöntem

**14. Tokenization ve embedding farkı?**

Tokenization kimlik atar (A=0,C=1,G=2,T=3,N=4). Embedding öğrenilebilir vektör atar. Merkezlenmiş 1/3/5-mer'ler 16+24+24=64 boyut verir, linear projection bunu 96 boyuta taşır.

**15. Q, K, V ne işe yarar?**

X embedding'lerinden üç ayrı öğrenilebilir projection ile Q,K,V çıkarılır. QKᵀ ile benzerlik hesaplanır, √d_k ile ölçeklenir, relative bias ve mask eklenir. Softmax ağırlıkları V ile çarpılarak bağlamsal pozisyon temsili elde edilir.

**16. Neden 6 attention head?**

96 model boyutu / 6 head = 16 özellik/head. Dört head 24 bp yarıçaplı lokal attention kullanır; iki head globaldir. Üç encoder bloğu vardır. Local mask uzak konumları skor öncesinde devre dışı bırakır.

**17. Transformer nasıl eğitildi?**

30K sentetik eğitim dizisi; 128 batch size, 0.0005 LR, AdamW. Dört başlık için segmentation, start, end, presence loss ve consistency loss kullanıldı. Validation segmentation loss üzerinden early stopping uygulanıp seed 42 checkpoint'i 8. epoch'ta seçildi. Eğitim 16 epoch sürdü.

**18. M6a tam olarak nedir?**

Transformer start/end ve segmentation çıktılarından geçerli pencere başlangıçları için normalize edilmiş π(s) dağılımı üretir. İlk restart argmax, diğerleri dağılımdan konum örnekler. β=0 olduğu için Gibbs güncellemeleri yalnızca PWM skorlarıyla yürür.

**19. M6b'nin matematiksel formülü nedir?**

S_hybrid = S_PWM + β log₂(max(π(s),10⁻¹²)). p(s) ∝ 2^S_hybrid. β=1 rehberli final ayar, β=0 başlangıç-only. Transformer dondurulmuştur; Gibbs sırasında yeniden eğitilmez. En iyi hizalama klasik PWM amaç skoru ile seçilir.

**20. M7 güveni nasıl hesaplıyor?**

C = mean(presence) × (1 − mean(normalized entropy)). f=clip((C-c_low)/(c_high-c_low),0,1). β(t)=β_max f²+(β_max f−β_max f²)e^(−a t/T). Düşük güven düşük ağırlık demektir. Modelin yüksek güveni doğruluk garantisi değildir.

**21. M6/M7 negatif dizilerde ne yapıyor?**

OOPS keşfi pozitif grup varsayımıyla çalışır. Bağımsız karışık testte eğitimde öğrenilen PWM, validation ile kalibre edilen motif tespit eşiğiyle yeni dizilere uygulanır. Skor eşik altındaysa motif yok kararı verilir.

### Deneyler ve dürüst bilimsel yorum

**22. En güçlü sonucun nedir?**

Bağımsız testte F1 M6b=0.7356, M5=0.6214. Yaklaşık 11.4 yüzde puan artış. 2,000 bootstrap çekiminde %95 aralık +8.2–14.7 yüzde puan. Exact-start iki modelde de %72.5. İyileşmenin kapsamı baz F1 ve yanlış pozitif azaltılmasıdır.

**23. M2 neden bu kadar güçlü?**

M2 doğrudan bilinen JASPAR PWM'sini kullanan referans-bilgili bir baseline. Sentetik motifler de JASPAR'dan üretilmiştir. Ortak profil keşfeden M6'nın benzer sonuç vermesi yararlı, ancak referansla istatistiksel eşdeğerlik kanıtlanmış değildir.

**24. MEME ve STREME'den her zaman daha mı iyi?**

Bağımsız sentetik testte M6b F1 0.7356; MEME 0.6896; STREME 0.6289. Sekiz TF'li gerçek ENCODE profil korelasyonunda MEME 0.9429, M7 0.9252. Hangi yöntemin iyi olduğu veri ve metrikle değişir.

**25. Görülmemiş TF'lerde sonuçlar nasıl?**

FOXA1/GATA1 gerçek verisinde EM, M6/M7'den daha iyi. Dört yeni sentetik TF'de M7 exact-start %5.63, kalibrasyonlu M7 %1.46. Üç eğitim ailesinden öğrenilen Transformer yeni ailelerde sınırlı genelleniyor. Bu önemli sınırlamadır.

**26. CNN kontrolü neyi gösterdi?**

CNN 452,020, Transformer 452,046 parametre. Aynı 30K eğitim setinde orijinal validation F1 0.5423 vs 0.6989. Biological validation 0.5471 vs 0.7367. Donanım/precision farklı ve CNN tek seed; bu kontrollü kapasite karşılaştırmasıdır, tüm mimari etkenleri tek başına kanıtlamaz.

**27. p-value ve bootstrap ne demek?**

P-value, sıfır hipotezi altında gözlenen kadar uç bir sonucun olasılığıyla ilişkilidir. Orijinal pozitif testte M6b–M5 exact-start ham p=0.0241, Holm-adjusted p=0.0724; çoklu düzeltme sonrası %5 düzeyinde anlamlı değil. Bootstrap, eşli örnekleri yeniden örnekleyerek farkın değişkenliğini tahmin eder. Bu projedeki aralıklar dondurulmuş profillere koşulludur.

**28. JASPAR r=0.9252 neyi gösteriyor?**

Sekiz TF'nin hizalanmış PPM profillerindeki ortalama Pearson korelasyonu. Motif profilinin referansla benzerliği; gerçek genomdaki başlangıç konumunun %92.52 doğruluğu şeklinde yorumlanamaz.

**29. Kendi katkın ve kullanılan kütüphaneler nelerdir?**

Projede klasik yöntemlerin implementasyonu, custom attention ve M6/M7 entegrasyonu, veri hazırlama ve deney sistemi vardır. JASPAR/ENCODE dış veri kaynakları, PyTorch hesaplama kütüphanesi, MEME/STREME dış karşılaştırma araçlarıdır.

**30. Gelecek çalışma?**

Daha çok TF üzerinde eğitim, OOD güven kalibrasyonu, motif genişliği tahmini ve sıfır/bir veya çoklu motif keşfi. Şimdiki kapsam sabit W ve OOPS pozitif grup keşfi.

## Prova kontrolü

- M1, M2, M3 ve M4'ün temel formülünü kendi kelimelerinle açıklayabil.
- `src/models/attention.py` içerisindeki Q/K/V, matmul, softmax ve context satırlarını göster.
- `src/hybrid/transformer_guided_gibbs.py` içerisinde prior extraction, initialization ve ortak örnekleme döngüsünü göster.
- `src/hybrid/adaptive_gibbs.py` içerisindeki entropy, confidence ve beta schedule fonksiyonlarını açıklayabil.
- Sonuçların hangi veri bölümü ve hangi metrikle elde edildiğini söyle; canlı demo ile kayıtlı benchmark'ı ayır.
- 10 dakikanın üstünde bir sunum provası yap ve bu 30 sorudan rastgele 5'ini sesli cevapla.
