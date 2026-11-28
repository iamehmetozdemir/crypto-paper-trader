import pandas as pd
import pytest

import backtest
import config
from portfolio import Portfolio, expected_value


def no_correlation(first, second):
    return 0.0


def opened(portfolio, coin="ADA", side=1, fee=0.0, slip=0.0, entry=100.0):
    return portfolio.open(coin, side, entry, 0.01, "t0", "t1", {}, fee, slip)


def test_expected_value_picks_side_and_subtracts_cost():
    side, value = expected_value(0.4, 0.02, 0.001)
    assert side == -1 and value == pytest.approx(0.2 * 0.02 - 0.001)


def test_costs_are_charged_on_both_sides():
    portfolio = Portfolio(100)
    opened(portfolio, fee=0.001, slip=0.002)            # büyüklük 25
    trade = portfolio.close("ADA", 0.10, 0.001, 0.002)  # çıkış değeri 27.5
    assert trade["fees"] == pytest.approx(0.025 + 0.0275)
    assert trade["slippage"] == pytest.approx(0.05 + 0.055)
    assert portfolio.cash == pytest.approx(100 + trade["net"])


def test_short_exit_value_shrinks_when_short_wins():
    portfolio = Portfolio(100)
    opened(portfolio, side=-1)
    trade = portfolio.close("ADA", 0.10, 0.001)         # fiyat %10 düştü
    assert trade["fees"] == pytest.approx(25 * 0.9 * 0.001)


def test_open_positions_are_marked_to_market():
    portfolio = Portfolio(100)
    opened(portfolio, side=-1)
    assert portfolio.equity({"ADA": 110.0}) == pytest.approx(97.5)


def test_risk_rules():
    portfolio = Portfolio(150)
    opened(portfolio, "ADA")
    check = portfolio.blocked
    assert check("ADA", 1, {}, no_correlation) == "coin_acik"
    assert check("TRX", 1, {}, lambda a, b: 0.9) == "korelasyon"
    # Ters yönlü yüksek korelasyon riski ikiye katlamaz.
    assert check("TRX", -1, {}, lambda a, b: 0.9) is None
    # Negatif korelasyonda ters yön aynı bahistir.
    assert check("TRX", -1, {}, lambda a, b: -0.9) == "korelasyon"
    opened(portfolio, "TRX")
    opened(portfolio, "BNB")
    assert check("LTC", 1, {}, no_correlation) == "ayni_yon"
    opened(portfolio, "UNI", side=-1)
    assert check("LTC", -1, {}, no_correlation) == "yer_yok"
    assert Portfolio(30).blocked("ADA", 1, {}, no_correlation) == "kucuk_emir"


def test_state_round_trip():
    portfolio = Portfolio(100)
    opened(portfolio, fee=0.001)
    again = Portfolio.from_dict(portfolio.to_dict())
    assert again.to_dict() == portfolio.to_dict()


def table(rows):
    times = pd.date_range("2026-05-01", periods=rows, freq="5min", tz="UTC")
    frame = pd.DataFrame({"time": times, "coin": "ADA", "close": 100.0,
                          "barrier": 0.01})
    for name in ("long", "short", "maker_long", "maker_short"):
        frame[f"{name}_ret"] = 0.01 if "long" in name else -0.01
        frame[f"{name}_won"] = "long" in name
        frame[f"{name}_exit"] = times + pd.Timedelta(minutes=10)
    frame["maker_long_filled"] = False
    frame["maker_short_filled"] = False
    return frame


def test_backtest_trades_only_with_positive_edge():
    summary, trades, _ = backtest.simulate(
        table(6), pd.Series(0.5, range(6)).to_numpy(), backtest.TAKER)
    assert summary["islem"] == 0 and summary["son_bakiye"] == config.START_EQUITY


def test_backtest_one_position_per_coin_until_exit():
    probability = pd.Series(0.9, range(6)).to_numpy()
    summary, trades, curve = backtest.simulate(
        table(6), probability, backtest.TAKER)
    # Her işlem 10 dakika sürüyor, kararlar 5 dakikada bir: 3 işlem.
    assert summary["islem"] == 3 and summary["coin_acik"] == 3
    assert summary["son_bakiye"] == pytest.approx(
        config.START_EQUITY + trades["net"].sum())
    assert curve["equity"].iloc[-1] == pytest.approx(summary["son_bakiye"])


def test_unfilled_maker_orders_do_not_trade():
    probability = pd.Series(0.9, range(6)).to_numpy()
    summary, _, _ = backtest.simulate(table(6), probability, backtest.MAKER)
    assert summary["islem"] == 0 and summary["dolmayan"] == 6
