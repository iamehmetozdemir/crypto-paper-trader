"""Canlı sistemin testleri: sahte borsa ve sahte model, internet yok."""
import numpy as np
import pandas as pd
import pytest

import config
import paper
from portfolio import Position
from test_model import random_candles

START = pd.Timestamp("2026-01-01", tz="UTC")


def minutes(n):
    return START + pd.Timedelta(minutes=n)


def bars(rows):
    return pd.DataFrame(
        [{"open_time": minutes(i), "high": h, "low": l, "close": c}
         for i, (h, l, c) in enumerate(rows)])


def position(side=1, opened=0.5, hold=3):
    return Position("ADA", side, 100.0, 25.0, 0.01, str(minutes(opened)),
                    str(minutes(opened + hold)))


def test_stop_wins_when_both_touched():
    result = paper.check_exit(
        position(), bars([(100, 100, 100), (102, 98, 100)]))
    assert result[0] == -0.01 and result[3] == "zarar_durdur"


def test_target_in_entry_bar_is_ignored_but_stop_counts():
    assert paper.check_exit(position(), bars([(102, 100, 100)])) is None
    assert paper.check_exit(position(), bars([(100, 98, 100)]))[0] == -0.01


def test_short_target_and_timeout():
    won = paper.check_exit(
        position(side=-1), bars([(100, 100, 100), (100, 98.5, 99)]))
    assert won[:2] == (0.01, True)
    flat = [(100.1, 99.9, 100)] * 3 + [(100.1, 99.5, 99.6)]
    late = paper.check_exit(position(side=-1), bars(flat))
    assert late[3] == "sure_doldu" and late[0] == pytest.approx(0.004)


def test_parse_drops_open_bar_and_fills_quiet_minutes():
    def raw(i, price):
        return {"t": int(minutes(i).timestamp() * 1000), "o": price,
                "h": price, "l": price, "c": price, "v": "5", "n": 3}
    frame = paper.parse_candles(
        [raw(0, "10"), raw(2, "11"), raw(3, "12")], minutes(3.5))
    assert list(frame["open_time"]) == [minutes(0), minutes(1), minutes(2)]
    assert frame["close"].tolist() == [10, 10, 11]
    assert frame["volume"].tolist() == [5, 0, 5]


class FakeMarket:
    def __init__(self):
        self.data = {c: random_candles(1500, seed=i)
                     for i, c in enumerate(config.COINS)}

    def candles(self, coin, start, now):
        frame = self.data[coin]
        return frame[(frame["open_time"] >= start)
                     & (frame["open_time"] + paper.MINUTE <= now)]

    def quote(self, coin):
        raise AssertionError("beklenti negatifken fiyat istenmemeli")


class SureModel:
    def __init__(self, probability):
        self.probability = probability

    def predict(self, rows):
        return np.full(len(rows), self.probability)


def test_replace_waits_for_a_locked_file(tmp_path, monkeypatch):
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_text("yeni")
    real, calls = type(source).replace, []

    def flaky(self, other):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("kilitli")
        return real(self, other)

    monkeypatch.setattr(type(source), "replace", flaky)
    monkeypatch.setattr(paper.time, "sleep", lambda seconds: None)
    paper.replace_with_retry(source, target)
    assert target.read_text() == "yeni" and len(calls) == 3


def test_no_trade_without_edge(tmp_path):
    trader = paper.PaperTrader(tmp_path, FakeMarket(), SureModel(0.5), 240)
    trader.cycle(minutes(900.1))
    signals = pd.read_csv(tmp_path / "signals.csv")
    assert len(signals) == len(config.COINS)
    assert (signals["action"] == "beklenti_negatif").all()
    assert trader.portfolio.cash == config.START_EQUITY


def test_open_save_reload_and_close(tmp_path):
    market = FakeMarket()

    def quote(coin):
        last = market.data[coin]["close"].iloc[899]
        return last * 0.9999, last * 1.0001, minutes(900.1)

    market.quote = quote
    trader = paper.PaperTrader(tmp_path, market, SureModel(0.99), 240)
    trader.cycle(minutes(900.1))
    held = len(trader.portfolio.positions)
    assert 0 < held <= config.MAX_SAME_SIDE
    for item in trader.portfolio.positions.values():
        assert item.entry > market.data[item.coin]["close"].iloc[899]

    again = paper.PaperTrader(tmp_path, market, SureModel(0.5), 240)
    assert again.portfolio.to_dict() == trader.portfolio.to_dict()
    again.cycle(minutes(1200.1))          # süre dolmuş olmalı
    assert not again.portfolio.positions
    trades = pd.read_csv(tmp_path / "trades.csv")
    assert len(trades) == held
    assert again.portfolio.cash == pytest.approx(
        config.START_EQUITY + trades["net"].sum())


def test_no_cost_mode_charges_nothing(tmp_path):
    market = FakeMarket()
    market.quote = lambda coin: (market.data[coin]["close"].iloc[899],) * 2 + (
        minutes(900.1),)
    trader = paper.PaperTrader(tmp_path, market, SureModel(0.5001), 240,
                               fee=0.0, slippage=0.0)
    trader.cycle(minutes(900.1))
    # Maliyet sıfırken en küçük üstünlük bile işlem açmaya yeter.
    assert trader.portfolio.positions and trader.portfolio.fees == 0
    assert trader.portfolio.cash == config.START_EQUITY
    trader.cycle(minutes(1200.1))
    trades = pd.read_csv(tmp_path / "trades.csv")
    assert (trades["fees"] == 0).all() and (trades["slippage"] == 0).all()


def test_same_decision_is_not_repeated_and_stale_one_is_skipped(tmp_path):
    trader = paper.PaperTrader(tmp_path, FakeMarket(), SureModel(0.5), 240)
    trader.cycle(minutes(900.1))
    trader.cycle(minutes(901.1))
    trader.cycle(minutes(908.1))          # 905 kararından 3 dk sonra: bayat
    assert len(pd.read_csv(tmp_path / "signals.csv")) == len(config.COINS)
