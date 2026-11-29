# Crypto Paper Trader

[English](README.md) · **Türkçe**

**[Canlı demo](https://iamehmetozdemir.github.io/crypto-paper-trader/)**: model tarayıcında canlı veriyle çalışıyor. Sayfa işlem
maliyeti sıfır varsayılarak açılıyor; komisyonun etkisini görmek için Taker ya da
Maker'ı seç.

150 doları birkaç saatte binlerce dolar yapan botlarla ilgili paylaşımlar görünce
fikri kendim denemek istedim: kısa vadeli fiyat hareketini tahmin eden bir model,
komisyonu ödedikten sonra gerçekten para kazanabilir mi? Buradaki her şey sahte
parayla çalışıyor. Cüzdan yok, API anahtarı yok, hiçbir yere emir gitmiyor.

**Kısa cevap: bu kurulumla hayır.** Model yazı turadan biraz iyi (AUC 0,52
civarı), ama işlem maliyetleri eklenince hiçbir şey yapmamaktan daha kötü sonuç
veriyor.

Bu bir öğrenme projesi, yatırım tavsiyesi değil.

## Nasıl çalışıyor

1. 8 coin (ADA, TRX, BNB, DOGE, BCH, NEAR, UNI, LTC) için bir yıllık 1 dakikalık
   mumlar Binance'ten iniyor.
2. 5 dakikada bir, yalnızca geçmiş mumlardan özellikler çıkarılıyor: getiri,
   oynaklık, hacim, fiyatın son aralıktaki yeri, piyasa ortalaması ve saat.
3. Soru şu: fiyat önce üst sınıra mı alt sınıra mı değecek? Piyasa hareketliyken
   sınırlar genişliyor.
4. LightGBM (karşılaştırma için lojistik regresyon da) ay ay eğitiliyor; her
   zaman tahmin edilen aydan önceki veriyle.
5. Sahte pozisyon yalnızca beklenen getiri maliyetten büyükse açılıyor.
6. Aynı kurallar Hyperliquid'in herkese açık verisiyle canlı çalışıyor.

| Dosya | Ne yapıyor |
|---|---|
| `download_history.py` | Geçmiş veriyi indirip kontrol ediyor |
| `record_orderbook.py` | Canlı emir defterini ve işlemleri kaydediyor |
| `features.py` | Özellikler ve etiketler (eğitimde ve canlıda aynı) |
| `train.py` | Ay ay eğitim |
| `portfolio.py` | Pozisyon büyüklüğü, komisyon, risk kuralları |
| `backtest.py` | Maliyetli simülasyon ve rastgele karşılaştırma |
| `analyze.py`, `calibrate.py` | Neden kaybettiğine bakmak için |
| `paper.py` | Canlı simülasyon |
| `dashboard.py` | Streamlit paneli |
| `export_web.py`, `docs/` | Tarayıcı demosu (aynı model JavaScript'e taşındı, bir test karşılaştırıyor) |

## Çalıştırma

Python 3.13 kullandım.

```bash
pip install -r requirements.txt
python -m pytest -q
python download_history.py --yes   # yaklaşık 147 MB
python train.py
python backtest.py                 # bende yaklaşık 9 dakika sürdü
python train.py --holdout
python backtest.py --holdout
python train.py --final 240
python analyze.py
python analyze.py --holdout
python calibrate.py
python export_web.py               # demo dosyalarını yeniler
```

Canlı simülasyon ve panel:

```bash
python paper.py                    # komisyonsuz için --no-costs
streamlit run dashboard.py
```

## Sonuçlar

Pozisyonlar en fazla 240 dakika açık kalıyor, her deneme 150 dolarla başlıyor.
240 dakikayı, Mayıs–Ağustos 2026'da ortalama AUC'si en yüksek olduğu için seçtim.
Eylül ve Ekim'i sona sakladım.

| Model (AUC, 0,50 = yazı tura) | May–Ağu | Eyl–Eki |
|---|---|---|
| LightGBM | 0,524 | 0,518 |
| Lojistik regresyon | 0,511 | 0,514 |
| "Yükseldiyse yükselmeye devam eder" | 0,505 | 0,509 |

Son bakiye (hiçbir şey yapmamak = **150,00 $**):

| Dönem | Maliyet | LightGBM | Lojistik | Rastgele: medyan (%5–%95) |
|---|---|---|---|---|
| May–Ağu | taker | 76,30 | 49,83 | 46,28 (39,71–65,00) |
| May–Ağu | maker | 79,57 | 78,53 | 63,62 (48,17–90,16) |
| May–Ağu | maliyetsiz | 196,97 | 120,51 | 154,75 (109,71–194,52) |
| Eyl–Eki | taker | 110,49 | 82,43 | 81,85 (60,88–97,14) |
| Eyl–Eki | maker | 101,02 | 96,64 | 98,68 (75,41–116,87) |
| Eyl–Eki | maliyetsiz | 176,19 | 128,25 | 152,03 (108,99–198,65) |

Maliyetli 24 kurulum denedim (3 süre, 2 model, 2 dönem, 2 emir tipi). Yalnızca
biri 150 doların üstünde bitti: Eylül–Ekim'de 15 dakikalık lojistik taker
(152,93 $, 136 işlem). Aynı kurulum Mayıs–Ağustos'ta kaybettiği için bunu bir şeyin
kanıtı saymıyorum.

## Ne öğrendim

- **Komisyon sandığımdan önemliymiş.** Mayıs–Ağustos'ta ortalama sinyal maliyet
  öncesi %0,014 kazandırdı; taker pozisyon açıp kapatmak ise %0,11 tutuyor.
- **Model fazla emin.** Yaklaşık %60 dediğinde olay %54 gerçekleşti. Bu yüzden
  "buna değer mi?" filtresi gereğinden çok işlem açtı.
- **Daha emin olmak daha çok kâr demek değil.** Eylül–Ekim'de en emin %1'lik
  sinyaller, maliyet öncesinde bile ortalama %0,12 kaybettirdi.
- **Fiyat hareketi dışındaki şeylere yaslanıyor.** Son modelin kazancının yaklaşık
  %20'si uzun dönem oynaklıktan, %24'ü saatten, %12'si hangi coin olduğundan
  geliyor. Bunlar yalnızca bu döneme özgü olabilir.
- **Rastgeleyi geçmek yetmiyor.** LightGBM taker denemelerinde rastgele
  karşılaştırmayı geçti, ama rastgele sürüm daha çok işlem açıp daha çok komisyon
  ödedi; farkın tamamı tahmin becerisi değil. Maker denemelerinde rastgele
  aralığın içinde kaldı.

### Kalibrasyon deneyi

Olasılıkları yalnızca önceki ayların tahminleriyle düzelttim (bu yüzden ilk dönem
Haziran–Ağustos).

| Dönem | Maliyet | Önce | Sonra | İşlem sayısı |
|---|---|---|---|---|
| Haz–Ağu | taker | 75,61 | 75,64 | 2640 → 1907 |
| Haz–Ağu | maker | 76,62 | 83,82 | 2873 → 2357 |
| Eyl–Eki | taker | 110,49 | 124,51 | 1876 → 875 |
| Eyl–Eki | maker | 101,02 | 110,64 | 2027 → 1295 |

Daha az işlem, aynı ya da daha küçük kayıp, ama yine kâr yok. Bunu Eylül–Ekim
sonuçlarını gördükten sonra eklediğim için o iki satır bağımsız kanıt değil.

## Kurallar ve maliyetler

- En fazla 4 pozisyon, aynı yönde en fazla 3, yüksek korelasyonlu coine ikinci
  bahis yok, kaldıraç yok, 10 dolardan küçük emir yok (bu yüzden bakiyesi 40
  doların altına inen deneme işlem açmayı bırakıyor).
- Taker: her iki tarafta %0,045 komisyon ve %0,01 kayma. Maker: %0,015 komisyon;
  giriş emri yalnızca fiyat içinden geçerse dolmuş sayılıyor.
- Aynı mum iki sınıra da değerse zarar sayılıyor.

## Eksikler

- Fonlama ücreti hesaba katılmıyor.
- Eğitim Binance, canlı simülasyon Hyperliquid verisiyle yapılıyor.
- Zarar durdurma tam fiyatından doluyor; bu iyimser. Emir defteri derinliği
  modellenmiyor.
- Beklenen getiri hesabı süre dolduğu için kapanan işlemleri yok sayıyor.
- Bir yıllık veri ve altı test ayı çok değil.
- Kaydedilen emir defterini model henüz kullanmıyor. Taraf başına 5 seviye, yaklaşık
  saniyede iki kez geliyor (`fast` seçeneği olmadan yaklaşık 12 saniyede bir
  geliyordu).

Sırada denemek istediklerim: emir defteri özellikleri, daha uzun geçmiş ve yeni
fikirleri hiç bakmadığım aylarda sınamak.
