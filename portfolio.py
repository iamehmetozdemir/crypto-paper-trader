"""Sahte para portföyü ve risk kuralları. Backtest ile paper trading ortak kullanır."""
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

import config


def expected_value(probability: float, barrier: float, cost: float):
    """(yön, beklenen net getiri). Yön: +1 long, -1 short.

    Kaba yaklaşım: pozisyonun hedefe ya da zarar durdurmaya değeceği varsayılır.
    Süre dolup kapanan işlemleri hesaba katmadığı için beklentiyi büyük gösterir.
    """
    side = 1 if probability >= 0.5 else -1
    win = max(probability, 1 - probability)
    return side, (2 * win - 1) * barrier - cost


@dataclass
class Position:
    coin: str
    side: int
    entry: float
    notional: float
    barrier: float
    opened: str
    expires: str
    entry_fee: float = 0.0
    entry_slippage: float = 0.0


class Portfolio:
    def __init__(self, cash: float = config.START_EQUITY):
        self.cash = cash              # gerçekleşmiş bakiye
        self.fees = 0.0
        self.positions: dict[str, Position] = {}

    def equity(self, prices: dict[str, float]) -> float:
        """Açık pozisyonları güncel fiyattan değerleyerek bakiye."""
        return self.cash + sum(
            p.notional * p.side * (prices.get(c, p.entry) / p.entry - 1)
            for c, p in self.positions.items())

    def next_notional(self, prices: dict[str, float]) -> float:
        """Kaldıraç yok: her pozisyon bakiyenin eşit bir dilimi."""
        return max(self.equity(prices), 0.0) / config.MAX_POSITIONS

    def blocked(self, coin: str, side: int, prices: dict[str, float],
                correlation: Callable[[str, str], float]) -> str | None:
        """Yeni pozisyona engel varsa nedenini döndürür."""
        if coin in self.positions:
            return "coin_acik"
        if len(self.positions) >= config.MAX_POSITIONS:
            return "yer_yok"
        if sum(p.side == side for p in self.positions.values()) >= config.MAX_SAME_SIDE:
            return "ayni_yon"
        if self.next_notional(prices) < config.MIN_NOTIONAL:
            return "kucuk_emir"
        for other, position in self.positions.items():
            value = correlation(coin, other) * side * position.side
            if np.isfinite(value) and value > config.CORRELATION_LIMIT:
                return "korelasyon"
        return None

    def open(self, coin, side, entry, barrier, opened, expires, prices,
             fee_rate, slippage_rate=0.0) -> Position:
        notional = self.next_notional(prices)
        fee, slippage = notional * fee_rate, notional * slippage_rate
        self.cash -= fee + slippage
        self.fees += fee
        position = Position(coin, side, entry, notional, barrier, str(opened),
                            str(expires), fee, slippage)
        self.positions[coin] = position
        return position

    def close(self, coin: str, gross_return: float, fee_rate: float,
              slippage_rate: float = 0.0) -> dict:
        """gross_return: pozisyon yönüne göre, maliyetsiz getiri."""
        position = self.positions.pop(coin)
        # Çıkış maliyeti, kapanıştaki pozisyon büyüklüğünden hesaplanır.
        value = position.notional * (1 + position.side * gross_return)
        fee, slippage = value * fee_rate, value * slippage_rate
        gross = position.notional * gross_return
        self.cash += gross - fee - slippage
        self.fees += fee
        fees = position.entry_fee + fee
        slippage += position.entry_slippage
        return {**asdict(position), "gross_return": gross_return,
                "gross": gross, "fees": fees, "slippage": slippage,
                "net": gross - fees - slippage}

    def to_dict(self) -> dict:
        return {"cash": self.cash, "fees": self.fees,
                "positions": [asdict(p) for p in self.positions.values()]}

    @classmethod
    def from_dict(cls, state: dict) -> "Portfolio":
        portfolio = cls(state["cash"])
        portfolio.fees = state["fees"]
        portfolio.positions = {
            p["coin"]: Position(**p) for p in state["positions"]}
        return portfolio
