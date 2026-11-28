"""Hyperliquid'in açık WebSocket'inden emir defteri ve işlemleri kaydeder.

Cüzdan, anahtar veya hesap gerekmez; sadece herkese açık veri okunur.

    python record_orderbook.py --minutes 2     # kısa deneme
    python record_orderbook.py                 # Ctrl+C'ye kadar

Çıktı: data/live/YYYY-MM-DD-HH.jsonl.gz (saatlik dosyalar, UTC).
Bağlantı yeniden kurulunca aynı işlem tekrar gelebilir; analizde "id" ile
tekilleştirin.
"""
import argparse
import asyncio
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import websockets

import config

FLUSH_SECONDS = 10
PING_SECONDS = 30
SILENCE_SECONDS = 60


def subscriptions(coins: list[str]) -> list[dict]:
    # fast=True olmadan emir defteri yaklaşık 12 saniyede bir geliyor.
    return [
        {"method": "subscribe", "subscription": {"coin": coin, **options}}
        for coin in coins
        for options in ({"type": "l2Book", "fast": True}, {"type": "trades"})
    ]


def to_records(message: dict, received_ms: int) -> list[dict]:
    """Borsa mesajını kayıt satırlarına çevirir. İlgisiz mesajlar boş döner."""
    channel, data = message.get("channel"), message.get("data")
    if channel == "l2Book":
        bids, asks = (
            [[float(x["px"]), float(x["sz"])] for x in side[: config.BOOK_DEPTH]]
            for side in data["levels"]
        )
        return [{"type": "book", "coin": data["coin"], "time": data["time"],
                 "received": received_ms, "bids": bids, "asks": asks}]
    if channel == "trades":
        # Karşı tarafların cüzdan adresleri bilerek kaydedilmiyor.
        return [{"type": "trade", "coin": t["coin"], "time": t["time"],
                 "received": received_ms, "side": t["side"],
                 "px": float(t["px"]), "sz": float(t["sz"]), "id": t["tid"]}
                for t in data]
    return []


class Writer:
    """Satırları bellekte biriktirip saatlik gzip dosyalarına ekler.

    Her flush tam bir gzip bloğu yazar; program kapanırsa önceki bloklar sağlam kalır.
    """

    def __init__(self, directory: Path):
        self.directory = directory
        self.buffer: dict[str, list[str]] = {}
        self.count = 0
        self.last_flush = time.monotonic()

    def add(self, record: dict) -> None:
        hour = datetime.fromtimestamp(record["received"] / 1000, timezone.utc)
        self.buffer.setdefault(hour.strftime("%Y-%m-%d-%H"), []).append(
            json.dumps(record, separators=(",", ":"))
        )
        self.count += 1
        if time.monotonic() - self.last_flush >= FLUSH_SECONDS:
            self.flush()

    def flush(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for hour, lines in self.buffer.items():
            path = self.directory / f"{hour}.jsonl.gz"
            with gzip.open(path, "at", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        self.buffer.clear()
        self.last_flush = time.monotonic()
        print(f"{self.count} kayıt yazıldı", flush=True)


async def ping(socket) -> None:
    # Sunucu sessiz bağlantıyı kapatır; düzenli ping göndermek gerekir.
    while True:
        await asyncio.sleep(PING_SECONDS)
        await socket.send(json.dumps({"method": "ping"}))


async def listen(writer: Writer) -> None:
    delay = 1
    while True:
        try:
            async with websockets.connect(config.WS_URL, max_size=2**22) as socket:
                for request in subscriptions(config.COINS):
                    await socket.send(json.dumps(request))
                pinger = asyncio.create_task(ping(socket))
                try:
                    while True:
                        raw = await asyncio.wait_for(socket.recv(), SILENCE_SECONDS)
                        message = json.loads(raw)
                        if message.get("channel") == "error":
                            print(f"Borsa hatası: {message.get('data')}")
                        for record in to_records(message, time.time_ns() // 10**6):
                            writer.add(record)
                            delay = 1
                finally:
                    pinger.cancel()
        except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as error:
            print(f"Bağlantı koptu ({type(error).__name__}), {delay} sn sonra tekrar")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def run(minutes: float | None) -> None:
    writer = Writer(config.LIVE_DIR)
    try:
        await asyncio.wait_for(listen(writer), minutes * 60 if minutes else None)
    except asyncio.TimeoutError:
        pass
    finally:
        writer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, help="bu süre sonunda dur")
    try:
        asyncio.run(run(parser.parse_args().minutes))
    except KeyboardInterrupt:
        print("Durduruldu.")
