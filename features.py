"""Özellikler ve etiketler. Backtest ve canlı sistem aynı kodu kullanır.

Kural: t anındaki özellikler yalnızca t'ye kadar kapanmış mumlardan hesaplanır.
Yalnızca hem Binance'te hem Hyperliquid'de olan alanlar kullanılır
(fiyat, hacim, işlem sayısı).
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config

MINUTE = pd.Timedelta(minutes=1)
RETURNS = [1, 5, 15, 60, 240]

FEATURES = (
    [f"ret_{n}" for n in RETURNS]
    + ["vol_15", "vol_60", "vol_240", "vol_ratio", "dist_60", "dist_240",
       "pos_60", "pos_240", "volume_5", "volume_60", "trades_5", "range_15",
       "market_5", "market_15", "market_60", "relative_5", "relative_15",
       "relative_60", "hour_sin", "hour_cos", "coin_id"]
)


def to_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """Mumları eksiksiz bir dakika ızgarasına oturtur; eksikler NaN kalır."""
    frame = frame.set_index("open_time")
    grid = pd.date_range(frame.index[0], frame.index[-1], freq="min")
    return frame.reindex(grid)


def coin_features(grid: pd.DataFrame) -> pd.DataFrame:
    close, high, low = grid["close"], grid["high"], grid["low"]
    log_close = np.log(close)
    one = log_close.diff()
    out = pd.DataFrame(index=grid.index)
    for n in (15, 60, 240):
        out[f"vol_{n}"] = one.rolling(n).std()
    scale = out["vol_240"]
    for n in RETURNS:
        # Oynaklığa bölünür: farklı coinler karşılaştırılabilir olsun.
        out[f"ret_{n}"] = (log_close - log_close.shift(n)) / (scale * np.sqrt(n))
    out["vol_ratio"] = out["vol_15"] / scale
    for n in (60, 240):
        out[f"dist_{n}"] = (close / close.rolling(n).mean() - 1) / scale
        bottom, top = low.rolling(n).min(), high.rolling(n).max()
        width = top - bottom
        position = (close - bottom) / width.where(width > 0)
        out[f"pos_{n}"] = position.mask(width == 0, 0.5)
    volume = grid["volume"]
    base = volume.rolling(240).mean()
    out["volume_5"] = volume.rolling(5).mean() / base
    out["volume_60"] = volume.rolling(60).mean() / base
    out["trades_5"] = (grid["trades"].rolling(5).mean()
                       / grid["trades"].rolling(240).mean())
    out["range_15"] = ((high - low) / close).rolling(15).mean() / scale
    out["close"] = close
    return out


def build_features(candles: dict[str, pd.DataFrame], stride: int) -> pd.DataFrame:
    """Her coin için karar anlarındaki özellik satırlarını döndürür.

    "time" karar anıdır: son kullanılan mumun kapandığı dakika.
    """
    parts = []
    for coin, frame in candles.items():
        part = coin_features(to_grid(frame))
        part["time"] = part.index + MINUTE
        part["coin"] = coin
        part["coin_id"] = config.COINS.index(coin)
        minute_of_day = part["time"].dt.hour * 60 + part["time"].dt.minute
        parts.append(part[minute_of_day % stride == 0])
    table = pd.concat(parts, ignore_index=True)
    # Piyasa etkeni: aynı andaki tüm coinlerin ortalaması.
    for n in (5, 15, 60):
        table[f"market_{n}"] = table.groupby("time")[f"ret_{n}"].transform("mean")
        table[f"relative_{n}"] = table[f"ret_{n}"] - table[f"market_{n}"]
    angle = 2 * np.pi * (table["time"].dt.hour + table["time"].dt.minute / 60) / 24
    table["hour_sin"], table["hour_cos"] = np.sin(angle), np.cos(angle)
    table = table.replace([np.inf, -np.inf], np.nan)
    return table.dropna(subset=FEATURES).reset_index(drop=True)


def first_true(hits: np.ndarray) -> np.ndarray:
    """Her satırda ilk True'nun sırası; hiç yoksa sütun sayısı."""
    return np.where(hits.any(axis=1), hits.argmax(axis=1), hits.shape[1])


def side_outcome(take, stop, final_return, barrier):
    """Tek yön için (getiri, çıkış sırası, hedefe değdi mi).

    Aynı mumda hem hedef hem zarar durdurma görülürse zarar sayılır.
    """
    horizon_end = take["size"] - 1
    stopped = (stop["first"] <= take["first"]) & (stop["first"] < take["size"])
    won = take["first"] < stop["first"]
    result = np.where(stopped, -barrier, np.where(won, barrier, final_return))
    offset = np.where(stopped, stop["first"],
                      np.where(won, take["first"], horizon_end))
    return result, offset, won


def outcomes(high, low, close, index, entry, barrier, horizon, maker=False):
    """index'teki karardan sonraki `horizon` mumda ne olduğunu hesaplar.

    maker=True ise giriş mumunda kâr hedefi sayılmaz: limit emrin o mumun
    neresinde dolduğu bilinmez.
    """
    highs = sliding_window_view(high, horizon)[index + 1]
    lows = sliding_window_view(low, horizon)[index + 1]
    up = highs >= (entry * (1 + barrier))[:, None]
    down = lows <= (entry * (1 - barrier))[:, None]
    final = close[index + horizon] / entry - 1

    def side(sign):
        take, stop = (up, down) if sign > 0 else (down, up)
        if maker:
            take = take.copy()
            take[:, 0] = False
        return side_outcome(
            {"first": first_true(take), "size": horizon},
            {"first": first_true(stop), "size": horizon},
            sign * final, barrier,
        )

    first_up, first_down = first_true(up), first_true(down)
    label = np.where(first_up < first_down, 1.0,
                     np.where(first_down < first_up, 0.0, np.nan))
    complete = ~(np.isnan(highs).any(axis=1) | np.isnan(final))
    return label, side(1), side(-1), complete


def add_labels(table: pd.DataFrame, candles: dict[str, pd.DataFrame],
               horizon: int, chunk: int = 20_000) -> pd.DataFrame:
    """Her satıra gelecekte olanı ekler. Bu sütunlar özellik DEĞİLDİR."""
    parts = []
    for coin, rows in table.groupby("coin", sort=False):
        grid = to_grid(candles[coin])
        open_, high, low, close = (
            grid[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        index = grid.index.get_indexer(rows["time"] - MINUTE)
        usable = index + horizon < len(grid)
        rows, index = rows[usable], index[usable]
        for start in range(0, len(rows), chunk):
            block = rows.iloc[start:start + chunk].copy()
            at = index[start:start + chunk]
            barrier = (config.BARRIER_K * block["vol_240"].to_numpy()
                       * np.sqrt(horizon))
            block["barrier"] = barrier

            # Taker: bir sonraki mumun açılışından hemen girilir.
            label, long_, short, complete = outcomes(
                high, low, close, at, open_[at + 1], barrier, horizon)
            block["label"] = label
            valid = complete & ~np.isnan(open_[at + 1])
            # Maker: karar fiyatına limit emir; fiyat içinden geçerse dolar.
            limit = close[at]
            _, m_long, m_short, _ = outcomes(
                high, low, close, at, limit, barrier, horizon, maker=True)
            block["maker_long_filled"] = low[at + 1] < limit
            block["maker_short_filled"] = high[at + 1] > limit
            for name, (result, offset, won) in (
                ("long", long_), ("short", short),
                ("maker_long", m_long), ("maker_short", m_short),
            ):
                block[f"{name}_ret"] = result
                block[f"{name}_won"] = won
                block[f"{name}_exit"] = (
                    block["time"] + pd.to_timedelta(offset + 1, unit="min"))
            parts.append(block[valid])
    return pd.concat(parts, ignore_index=True).sort_values(
        ["time", "coin"], ignore_index=True)


def load_candles() -> dict[str, pd.DataFrame]:
    return {
        coin: pd.read_parquet(config.CANDLE_DIR / f"{coin}.parquet")
        for coin in config.COINS
    }
