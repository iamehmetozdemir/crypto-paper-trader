"""Geçmiş 1 dakikalık mumları indirir, doğrular ve parquet'e çevirir.

    python download_history.py          # sadece liste ve boyut, indirme yok
    python download_history.py --yes    # indir, doğrula, dönüştür
"""
import argparse
import hashlib
import io
import sys
import zipfile

import pandas as pd
import requests

import config

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
    "ignore",
]
MINUTE = pd.Timedelta(minutes=1)


def months(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def file_url(coin: str, month: str) -> str:
    symbol = f"{coin}USDT"
    name = f"{symbol}-{config.INTERVAL}-{month}.zip"
    return f"{config.HISTORY_URL}/{symbol}/{config.INTERVAL}/{name}"


def verify_checksum(content: bytes, checksum_text: str) -> None:
    expected = checksum_text.split()[0].lower()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 uyuşmuyor: beklenen {expected}, gelen {actual}")


def parse_zip(content: bytes) -> pd.DataFrame:
    """Zip içindeki tek CSV'yi okur. Başlık satırı olsa da olmasa da çalışır."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        raw = archive.read(archive.namelist()[0])
    has_header = raw.startswith(b"open_time")
    frame = pd.read_csv(
        io.BytesIO(raw), header=None, names=COLUMNS, skiprows=int(has_header)
    )
    stamp = frame["open_time"].astype("int64")
    # 10^14'ten büyük damgalar mikrosaniyedir, küçükler milisaniye.
    unit = "us" if stamp.iloc[0] > 10**14 else "ms"
    frame["open_time"] = pd.to_datetime(stamp, unit=unit, utc=True)
    return frame.drop(columns=["close_time", "ignore"])


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tekrarları ve bozuk satırları atar, ne bulduğunu raporlar.

    Eksik dakikalar doldurulmaz: uydurma fiyat modeli yanıltır.
    """
    total = len(frame)
    frame = frame.sort_values("open_time").drop_duplicates("open_time")
    duplicates = total - len(frame)

    prices = frame[["open", "high", "low", "close"]]
    valid = (
        (prices > 0).all(axis=1)
        & (frame["high"] >= prices.max(axis=1))
        & (frame["low"] <= prices.min(axis=1))
        & (frame["volume"] >= 0)
    )
    bad = int((~valid).sum())
    frame = frame[valid].reset_index(drop=True)

    steps = frame["open_time"].diff().dropna()
    missing = int((steps[steps > MINUTE] / MINUTE - 1).sum())
    report = {
        "satir": len(frame),
        "tekrar": duplicates,
        "bozuk": bad,
        "eksik_dakika": missing,
        "en_uzun_bosluk": str(steps.max()) if len(steps) else "-",
    }
    return frame, report


def planned_size(session: requests.Session, urls: list[str]) -> int:
    total = 0
    for url in urls:
        response = session.head(url, timeout=30)
        response.raise_for_status()
        total += int(response.headers["Content-Length"])
    return total


def fetch(session: requests.Session, url: str) -> bytes:
    """Dosyayı diskte yoksa indirir. Her durumda SHA256 ile doğrular."""
    path = config.RAW_DIR / url.rsplit("/", 1)[1]
    checksum = session.get(url + ".CHECKSUM", timeout=30)
    checksum.raise_for_status()
    if path.exists():
        content = path.read_bytes()
    else:
        response = session.get(url, timeout=120)
        response.raise_for_status()
        content = response.content
    verify_checksum(content, checksum.text)
    path.write_bytes(content)
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="gerçekten indir")
    args = parser.parse_args()

    wanted = months(config.START_MONTH, config.END_MONTH)
    session = requests.Session()

    if not args.yes:
        urls = [file_url(c, m) for c in config.COINS for m in wanted]
        size = planned_size(session, urls)
        print(f"{len(urls)} zip dosyası, {len(config.COINS)} coin, "
              f"{wanted[0]} .. {wanted[-1]}")
        print(f"Toplam indirme: {size / 1e6:.1f} MB (kaynak: data.binance.vision)")
        print("İndirmek için: python download_history.py --yes")
        return 0

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.CANDLE_DIR.mkdir(parents=True, exist_ok=True)
    reports = {}
    for coin in config.COINS:
        print(f"{coin} ...", flush=True)
        parts = [parse_zip(fetch(session, file_url(coin, m))) for m in wanted]
        frame, reports[coin] = clean(pd.concat(parts, ignore_index=True))
        frame.to_parquet(config.CANDLE_DIR / f"{coin}.parquet", index=False)
    print(pd.DataFrame(reports).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
