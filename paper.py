"""Canlı veriyle sahte para (paper trading). Hiçbir yere emir gönderilmez.

    python paper.py                 # Ctrl+C'ye kadar
    python paper.py --minutes 15
    python paper.py --once          # tek tur
    python paper.py --reset         # sahte bakiyeyi ve kayıtları sıfırla
    python paper.py --no-costs      # komisyon ve kayma sıfır (gerçekçi değil)

Cüzdan ve anahtar kullanılmaz; yalnızca Hyperliquid'in herkese açık verisi
okunur. Taker senaryosu: alırken en iyi satış, satarken en iyi alış fiyatı.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

import config
import features
from portfolio import Portfolio, expected_value

MINUTE = features.MINUTE
HISTORY_MINUTES = 600        # özellikler için en az 241 dakika gerekir
LOOP_SECONDS = 60


class Market:
    """Hyperliquid herkese açık bilgi API'si."""

    def __init__(self):
        self.session = requests.Session()

    def _post(self, body: dict):
        for attempt in range(4):
            try:
                response = self.session.post(
                    config.INFO_URL, json=body, timeout=20)
                response.raise_for_status()
                return response.json()
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def candles(self, coin: str, start: pd.Timestamp,
                now: pd.Timestamp) -> pd.DataFrame:
        raw = self._post({"type": "candleSnapshot", "req": {
            "coin": coin, "interval": "1m",
            "startTime": int(start.timestamp() * 1000),
            "endTime": int(now.timestamp() * 1000)}})
        return parse_candles(raw, now)

    def quote(self, coin: str) -> tuple[float, float, pd.Timestamp]:
        """(en iyi alış, en iyi satış, borsa saati)"""
        book = self._post({"type": "l2Book", "coin": coin})
        bids, asks = book["levels"]
        return (float(bids[0]["px"]), float(asks[0]["px"]),
                pd.Timestamp(book["time"], unit="ms", tz="UTC"))


def parse_candles(raw: list[dict], now: pd.Timestamp) -> pd.DataFrame:
    """Yalnızca kapanmış mumları döndürür; işlemsiz dakikaları doldurur."""
    frame = pd.DataFrame(
        [{"open_time": c["t"], "open": float(c["o"]), "high": float(c["h"]),
          "low": float(c["l"]), "close": float(c["c"]), "volume": float(c["v"]),
          "trades": c["n"]} for c in raw],
        columns=["open_time", "open", "high", "low", "close", "volume", "trades"])
    frame["open_time"] = pd.to_datetime(
        frame["open_time"].astype("int64"), unit="ms", utc=True)
    frame = frame[frame["open_time"] + MINUTE <= now]
    if frame.empty:
        return frame
    frame = features.to_grid(frame.drop_duplicates("open_time")
                             .sort_values("open_time"))
    # İşlem olmayan dakika: fiyat değişmedi, hacim sıfır.
    frame["close"] = frame["close"].ffill()
    for column in ("open", "high", "low"):
        frame[column] = frame[column].fillna(frame["close"])
    frame[["volume", "trades"]] = frame[["volume", "trades"]].fillna(0)
    return frame.rename_axis("open_time").reset_index()


def check_exit(position, candles: pd.DataFrame):
    """Girişten sonraki mumlara bakar. Çıkış yoksa None.

    Döndürür: (getiri, hedefe değdi mi, çıkış zamanı, neden).
    Backtest ile aynı kural: aynı mumda ikisi de görülürse zarar sayılır.
    Girişin yapıldığı yarım mumda yalnızca zarar durdurma sayılır.
    """
    opened, expires = pd.Timestamp(position.opened), pd.Timestamp(position.expires)
    after = candles[candles["open_time"] + MINUTE > opened]
    entry, side, barrier = position.entry, position.side, position.barrier
    for bar in after.itertuples():
        up = bar.high >= entry * (1 + barrier)
        down = bar.low <= entry * (1 - barrier)
        take, stop = (up, down) if side > 0 else (down, up)
        closed = bar.open_time + MINUTE
        if stop:
            return -barrier, False, closed, "zarar_durdur"
        if take and bar.open_time >= opened:
            return barrier, True, closed, "hedef"
        if closed >= expires:
            return side * (bar.close / entry - 1), False, closed, "sure_doldu"
    return None


def replace_with_retry(source: Path, target: Path, attempts: int = 20) -> None:
    """Windows'ta hedef dosya başka bir program tarafından kısa süre açık
    tutulursa (virüs tarayıcı, panel) değiştirme reddedilir; bekleyip dene."""
    for attempt in range(attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def append_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(
            path, mode="a", header=not path.exists(), index=False)


class PaperTrader:
    def __init__(self, directory: Path, market, model, horizon: int,
                 fee: float = config.TAKER_FEE,
                 slippage: float = config.SLIPPAGE):
        self.directory, self.market, self.model = directory, market, model
        self.horizon, self.fee, self.slippage = horizon, fee, slippage
        directory.mkdir(parents=True, exist_ok=True)
        self.state_path = directory / "state.json"
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.portfolio = Portfolio.from_dict(state["portfolio"])
            self.last_decision = state["last_decision"]
        else:
            self.portfolio, self.last_decision = Portfolio(), None

    def save(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(
            {"portfolio": self.portfolio.to_dict(),
             "last_decision": self.last_decision}, indent=2), encoding="utf-8")
        replace_with_retry(temporary, self.state_path)  # yarım dosya kalmasın

    def close_finished(self, candles: dict, now: pd.Timestamp) -> list[dict]:
        closed = []
        for coin, position in list(self.portfolio.positions.items()):
            data = candles.get(coin)
            if data is None or data.empty:
                continue
            first = data["open_time"].iloc[0]
            if first > pd.Timestamp(position.opened):
                # Program uzun süre kapalı kalmış: eksik dakikaları da getir.
                data = self.market.candles(
                    coin, pd.Timestamp(position.opened).floor("min"), now)
            result = check_exit(position, data)
            if result is None:
                continue
            gross, _, when, reason = result
            if data["open_time"].iloc[0] > pd.Timestamp(position.opened):
                reason += "_veri_eksik"
            trade = self.portfolio.close(coin, gross, self.fee, self.slippage)
            closed.append({**trade, "closed": when, "reason": reason})
        return closed

    def decide(self, candles: dict, prices: dict, now: pd.Timestamp) -> list[dict]:
        """En son 5 dakikalık karar anı için sinyal üretir, uygunsa açar."""
        decision = now.floor(f"{config.STRIDE_MINUTES}min")
        if self.last_decision == str(decision):
            return []
        # Bayat sinyalle işlem açma.
        if now - decision > pd.Timedelta(minutes=2):
            return []
        table = features.build_features(
            {c: d[d["open_time"] < decision] for c, d in candles.items()},
            config.STRIDE_MINUTES)
        rows = table[table["time"] == decision]
        # Piyasa özellikleri tüm coinleri gerektirir.
        if len(rows) != len(config.COINS):
            print(f"{decision:%H:%M} eksik veri ({len(rows)} coin), tur atlandı")
            return []
        self.last_decision = str(decision)
        probability = self.model.predict(rows[features.FEATURES])
        cost = 2 * (self.fee + self.slippage)
        signals = []
        for row, p in zip(rows.itertuples(), probability):
            barrier = config.BARRIER_K * row.vol_240 * np.sqrt(self.horizon)
            side, value = expected_value(p, barrier, cost)
            signals.append({"time": decision, "coin": row.coin, "p_up": p,
                            "barrier": barrier, "side": side, "ev": value,
                            "action": "beklenti_negatif"})
        returns = pd.DataFrame({
            c: d.set_index("open_time")["close"] for c, d in candles.items()
        }).resample(f"{config.STRIDE_MINUTES}min").last().pct_change(
            fill_method=None).tail(config.CORRELATION_STEPS)
        matrix = returns.corr(min_periods=30)
        for signal in sorted(signals, key=lambda s: -s["ev"]):
            if signal["ev"] <= 0:
                continue
            coin, side = signal["coin"], signal["side"]
            reason = self.portfolio.blocked(
                coin, side, prices, lambda a, b: matrix.at[a, b])
            if reason:
                signal["action"] = reason
                continue
            bid, ask, quoted = self.market.quote(coin)
            self.portfolio.open(
                coin, side, ask if side > 0 else bid, signal["barrier"],
                quoted, quoted + pd.Timedelta(minutes=self.horizon), prices,
                self.fee, self.slippage)
            signal["action"] = "acildi"
        return signals

    def cycle(self, now: pd.Timestamp) -> None:
        start = now.floor("min") - pd.Timedelta(minutes=HISTORY_MINUTES)
        candles = {c: self.market.candles(c, start, now) for c in config.COINS}
        closed = self.close_finished(candles, now)
        # Sonraki adım hata verse bile kapanan işlemler kaybolmasın.
        append_csv(self.directory / "trades.csv", closed)
        self.save()
        prices = {c: d["close"].iloc[-1] for c, d in candles.items() if len(d)}
        signals = self.decide(candles, prices, now)
        equity = self.portfolio.equity(prices)
        self.save()
        append_csv(self.directory / "signals.csv", signals)
        append_csv(self.directory / "equity.csv", [{
            "time": now, "equity": equity, "cash": self.portfolio.cash,
            "open_positions": len(self.portfolio.positions)}])
        best = max((s["ev"] for s in signals), default=None)
        note = (", yeni karar yok (kararlar 5 dakikada bir)" if best is None
                else f", en iyi beklenti %{best * 100:+.3f}")
        print(f"{now:%H:%M:%S} UTC  bakiye {equity:.2f}  açık "
              f"{len(self.portfolio.positions)}  kapanan {len(closed)}{note}",
              flush=True)


def load_model():
    text = (config.MODEL_DIR / "model.txt").read_text(encoding="utf-8")
    meta = json.loads(
        (config.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    if meta["features"] != list(features.FEATURES):
        raise SystemExit("Model eski özelliklerle eğitilmiş: train.py --final")
    return lgb.Booster(model_str=text), meta["horizon"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--no-costs", action="store_true")
    args = parser.parse_args()
    # İki mod ayrı bakiye ve kayıt tutar.
    directory = config.PAPER_FREE_DIR if args.no_costs else config.PAPER_DIR
    costs = {"fee": 0.0, "slippage": 0.0} if args.no_costs else {}

    if args.reset:
        for name in ("state.json", "trades.csv", "signals.csv", "equity.csv"):
            (directory / name).unlink(missing_ok=True)
        print("Sahte bakiye sıfırlandı.")
        return

    model, horizon = load_model()
    market = Market()
    trader = PaperTrader(directory, market, model, horizon, **costs)
    if args.no_costs:
        print("Komisyonsuz mod: sonuçlar gerçek işlemden iyi görünür.")
    end = time.monotonic() + args.minutes * 60 if args.minutes else None
    try:
        while True:
            try:
                # Bilgisayar saati kayabildiği için borsanın saati kullanılır.
                now = market.quote(config.COINS[0])[2]
                trader.cycle(now)
            except requests.RequestException as error:
                print(f"{datetime.now(timezone.utc):%H:%M:%S} bağlantı hatası: "
                      f"{type(error).__name__}")
            if args.once or (end and time.monotonic() >= end):
                break
            # Her dakikanın başından birkaç saniye sonra çalış.
            time.sleep(LOOP_SECONDS - time.time() % LOOP_SECONDS + 3)
    except KeyboardInterrupt:
        print("Durduruldu; durum kaydedildi.")


if __name__ == "__main__":
    main()
