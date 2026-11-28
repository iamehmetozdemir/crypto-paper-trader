# Crypto Paper Trader

Kripto vadeli işlemlerde kısa vadeli tahmin, komisyonu aşabiliyor mu? Bu proje
soruyu gerçek para kullanmadan sınar: veri toplar, model eğitir, geçmişte ve
canlı veride sahte parayla işlem açar.

**Kısa cevap: hayır.** Modelde zayıf bir sinyal var (AUC ≈ 0,52), ama maliyetler
eklenince seçilen kurulum hiç işlem yapmamaktan daha kötü sonuç veriyor.

> *English summary:* An end-to-end paper-trading study on 8 crypto perpetuals
> (1-minute data, LightGBM, walk-forward validation, fee-aware backtest, live
> simulation). The model has a weak edge before costs (AUC ≈ 0.52) that does not
> survive trading fees. No real money and no order submission.

Eğitim amaçlıdır; yatırım tavsiyesi değildir.

## Sistem

```
Binance 1 dk mumlar ─> özellikler ─> walk-forward eğitim ─> backtest
                          │                                    │
Hyperliquid canlı veri ───┴──> kaydedilen model ──> paper trading ──> panel
```

| Dosya | Görev |
|---|---|
| `download_history.py` | Geçmiş veriyi indirir, SHA256 ile doğrular, temizler |
| `record_orderbook.py` | Canlı emir defteri ve işlemleri kaydeder |
| `features.py` | Özellikler ve etiketler (eğitim ve canlıda aynı kod) |
| `train.py` | Aylık walk-forward eğitim, LightGBM ve lojistik regresyon |
| `portfolio.py` | Pozisyon boyutu, komisyon, risk kuralları |
| `backtest.py` | Maliyetli simülasyon ve rastgele karşılaştırma |
| `analyze.py` | Kalibrasyon, güven dilimleri, özellik önemi |
| `calibrate.py` | Olasılık kalibrasyonu deneyi |
| `paper.py` | Canlı veriyle sahte para |
| `dashboard.py` | Streamlit paneli |

## Kurulum

Python 3.13 ile geliştirildi.

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest -q
```

Sırasıyla (ilk komut yaklaşık 147 MB indirir):

```powershell
python download_history.py --yes
```

```powershell
python train.py
```

```powershell
python backtest.py
```

```powershell
python train.py --holdout
```

```powershell
python backtest.py --holdout
```

```powershell
python train.py --final 240
```

```powershell
python analyze.py
```

```powershell
python analyze.py --holdout
```

```powershell
python calibrate.py
```

Doğrulama backtest'i geliştirme bilgisayarında yaklaşık 9 dakika sürdü.

Canlı simülasyon ve panel:

```powershell
python paper.py
```

```powershell
streamlit run dashboard.py
```

## Yöntem

- **Veri:** ADA, TRX, BNB, DOGE, BCH, NEAR, UNI, LTC; Kasım 2025 – Ekim 2026,
  coin başına 525.600 dakikalık mum. Tekrar, bozuk satır ve eksik dakika yok.
- **Karar:** 5 dakikada bir. Özellikler yalnızca kapanmış mumlardan hesaplanır:
  getiri, oynaklık, hacim, işlem sayısı, aralıktaki konum, piyasa ortalaması,
  saat.
- **Hedef:** Fiyat önce yukarıdaki mi, aşağıdaki mi bariyere değecek? Bariyer
  oynaklıkla ölçeklenir. En uzun süre 15, 60 veya 240 dakika.
- **Doğrulama:** Her ay yalnızca öncesindeki veriyle tahmin edilir. Etiketi test
  ayına taşan eğitim satırları atılır.
- **Seçim:** Süre, doğrulama aylarındaki ortalama AUC'ye göre seçildi (240 dk).
  Eylül–Ekim 2026 sona saklandı ve model ayarları sonuçlara göre değiştirilmedi.
- **İşlem kuralı:** Beklenen getiri maliyetten büyükse açılır. En fazla 4
  pozisyon, aynı yönde en fazla 3, yüksek korelasyonlu ikinci bahis yok,
  kaldıraç yok, 10 dolardan küçük emir açılmaz (bakiyesi 40 doların altına inen
  simülasyon bu yüzden durur).
- **Maliyet:** taker %0,045 + %0,01 kayma (her iki tarafta); maker %0,015.
  Maker girişte emir yalnızca fiyat içinden geçerse dolmuş sayılır.

## Sonuçlar

Süre 240 dk, başlangıç 150 dolar. Hiç işlem yapmamak: **150,00**.

### Model (AUC, 0,50 = yazı tura)

| Model | Doğrulama (May–Ağu) | Saklanan (Eyl–Eki) |
|---|---|---|
| LightGBM | 0,524 | 0,518 |
| Lojistik regresyon | 0,511 | 0,514 |
| "Yükselen yükselir" kuralı | 0,505 | 0,509 |

LightGBM aydan aya 0,500 ile 0,541 arasında değişti.

### Backtest son bakiyesi

| Dönem | Maliyet | LightGBM | Lojistik | Rastgele (medyan, %5–%95) |
|---|---|---|---|---|
| Doğrulama | taker | 76,30 | 49,83 | 46,28 (39,71–65,00) |
| Doğrulama | maker | 79,57 | 78,53 | 63,62 (48,17–90,16) |
| Doğrulama | maliyetsiz | 196,97 | 120,51 | 154,75 (109,71–194,52) |
| Saklanan | taker | 110,49 | 82,43 | 81,85 (60,88–97,14) |
| Saklanan | maker | 101,02 | 96,64 | 98,68 (75,41–116,87) |
| Saklanan | maliyetsiz | 176,19 | 128,25 | 152,03 (108,99–198,65) |

Tüm süreler, iki model, iki dönem ve iki maliyetli senaryo (24 kurulum) içinde
150 doların üstünde kalan yalnızca bir tane var: 15 dk lojistik taker, saklanan
dönemde 152,93 (136 işlem). Aynı kurulum doğrulamada 143,51 ile kaybetti. Bu
kadar denemede tek bir artı sonuç kanıt değildir.

## Neden kaybediyor?

1. **Maliyet sinyalden büyük.** Doğrulamada tüm sinyallerin maliyet öncesi
   ortalama getirisi %0,014; taker gidiş-dönüş maliyeti %0,11.
2. **Model fazla emin.** En yüksek olasılık diliminde ortalama tahmin 0,60,
   gerçekleşen 0,54. Beklenti filtresi bu yüzden gereğinden çok işlem açıyor.
3. **Güven, getiriye dönüşmüyor.** Saklanan dönemde en emin %1'lik dilimin
   maliyet öncesi ortalaması negatif (−%0,12).
4. **Fiyat dışı özellikler baskın.** Son modelde kazancın yaklaşık %20'si uzun
   dönem oynaklıktan, %24'ü saatten, %12'si coin kimliğinden geliyor. Bunların
   döneme özgü olabileceği bir risk.

LightGBM taker senaryosunda iki dönemde de rastgelenin %95 sınırının üstünde
kaldı. Ancak rastgele sürüm daha çok işlem açtığı için daha çok komisyon ödedi;
fark yalnızca tahmin gücü olarak okunmamalı. Maker senaryosunda ve saklanan
dönemin maliyetsiz sonucunda model rastgele aralığın içinde.

### Kalibrasyon deneyi

Olasılıklar yalnızca önceki ayların örneklem dışı tahminleriyle düzeltildi
(doğrulamada Haziran–Ağustos).

| Dönem | Maliyet | Ham | Kalibre | İşlem sayısı (ham → kalibre) |
|---|---|---|---|---|
| Doğrulama | taker | 75,61 | 75,64 | 2640 → 1907 |
| Doğrulama | maker | 76,62 | 83,82 | 2873 → 2357 |
| Saklanan | taker | 110,49 | 124,51 | 1876 → 875 |
| Saklanan | maker | 101,02 | 110,64 | 2027 → 1295 |

Daha az işlem açıldı ve kayıp aynı kaldı ya da azaldı, ama kâra geçmedi. Deney
saklanan dönem görüldükten sonra eklendiği için oradaki rakamlar bağımsız kanıt
değildir.

## Sınırlamalar

- Fonlama ücreti hesaba katılmaz.
- Eğitim Binance, canlı simülasyon Hyperliquid verisiyle yapılır.
- Hedef ve zarar durdurma tam fiyatından dolar sayılır; gerçekte zarar durdurma
  daha kötü dolabilir. Emir defteri derinliği modellenmez.
- Beklenti hesabı süre dolarak kapanan işlemleri yok sayar.
- Bir yıllık veri ve toplam altı test ayı, farklı piyasa koşulları için azdır.
- Canlı simülasyon dakikada bir kontrol eder; fiyatlar REST ile okunur.
- Emir defteri kaydı henüz modelde kullanılmıyor. Taraf başına 5 seviye, yaklaşık
  yarım saniyede bir gelir (`fast` seçeneği olmadan yaklaşık 12 saniyede bir
  geldi). Abone olunca eski işlemler de gönderilir; `id` ile tekilleştirin ve
  borsa saati olan `time` alanını kullanın.

## Sonraki adımlar

- Emir defteri dengesizliği gibi özellikler (yeterli kayıt biriktikten sonra)
- Daha uzun süreler ve daha uzun geçmiş
- Süre dolumunu da tahmin eden bir beklenti modeli
- Yeni fikirleri yeni, hiç bakılmamış bir dönemde sınamak
