"""Projenin tek ayar dosyası."""
import sys
from pathlib import Path

# Windows'ta çıktı yönlendirilince Türkçe harfler hata verebiliyor.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # Binance'ten inen zip dosyaları
CANDLE_DIR = ROOT / "data" / "candles"     # temizlenmiş parquet dosyaları
LIVE_DIR = ROOT / "data" / "live"          # Hyperliquid canlı kayıtları

COINS = ["ADA", "TRX", "BNB", "DOGE", "BCH", "NEAR", "UNI", "LTC"]

# Geçmiş veri: Binance USDT-M vadeli işlemler, 1 dakikalık mumlar.
# Canlı veri Hyperliquid'den geldiği için iki borsa farklıdır (README'ye bakın).
HISTORY_URL = "https://data.binance.vision/data/futures/um/monthly/klines"
INTERVAL = "1m"
START_MONTH = "2025-11"
END_MONTH = "2026-10"                      # dahil

PREDICTION_DIR = ROOT / "data" / "predictions"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
PAPER_DIR = ROOT / "data" / "paper"
PAPER_FREE_DIR = ROOT / "data" / "paper_free"

# Model. Bu ayarlar sonuçlara bakılmadan seçildi; sonuca göre değiştirmek
# test verisine uydurmak olur.
STRIDE_MINUTES = 5                         # 5 dakikada bir karar
HORIZONS = [15, 60, 240]                   # en uzun pozisyon süresi (dakika)
BARRIER_K = 1.0                            # hedef = K * oynaklık * karekök(süre)
VALIDATION_MONTHS = ["2026-05", "2026-06", "2026-07", "2026-08"]
HOLDOUT_MONTHS = ["2026-09", "2026-10"]    # en sona kadar dokunulmaz

# Maliyetler (oran). Hyperliquid başlangıç seviyesi.
TAKER_FEE = 0.00045
MAKER_FEE = 0.00015
SLIPPAGE = 0.0001                          # taker emirlerde varsayılan kayma

# Portföy
START_EQUITY = 150.0
MAX_POSITIONS = 4                          # her biri bakiyenin 1/4'ü, kaldıraç yok
MAX_SAME_SIDE = 3
MIN_NOTIONAL = 10.0                        # bundan küçük emir açılmaz (dolar)
CORRELATION_LIMIT = 0.8
CORRELATION_STEPS = 288                    # 5 dakikalık adımlarla son 24 saat

INFO_URL = "https://api.hyperliquid.xyz/info"
WS_URL = "wss://api.hyperliquid.xyz/ws"
BOOK_DEPTH = 5                             # "fast" akış taraf başına 5 seviye verir
