"""Gelecek bilgisinin sızmadığını ve etiketlerin doğru olduğunu sınar."""
import numpy as np
import pandas as pd
import pytest

import calibrate
import config
import features
import train


def random_candles(minutes=1500, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, minutes)))
    open_ = np.concatenate([[100], close[:-1]])
    return pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=minutes, freq="min",
                                   tz="UTC"),
        "open": open_, "close": close,
        "high": np.maximum(open_, close) * 1.0005,
        "low": np.minimum(open_, close) * 0.9995,
        "volume": rng.uniform(1, 10, minutes),
        "trades": rng.integers(1, 50, minutes),
    })


def two_coins():
    return {"ADA": random_candles(seed=1), "TRX": random_candles(seed=2)}


def test_features_do_not_change_when_future_changes():
    candles = two_coins()
    cut = candles["ADA"]["open_time"].iloc[900]
    altered = {coin: frame.copy() for coin, frame in candles.items()}
    for frame in altered.values():
        later = frame["open_time"] >= cut
        frame.loc[later, ["open", "high", "low", "close", "volume"]] *= 3
    before = features.build_features(candles, 5)
    after = features.build_features(altered, 5)
    # Karar anı cut'a eşit veya erken olan satırlar yalnızca eski mumları görür.
    keep = before["time"] <= cut
    assert keep.sum() > 100
    pd.testing.assert_frame_equal(
        before[keep].reset_index(drop=True),
        after[after["time"] <= cut].reset_index(drop=True))


def test_latest_row_matches_history():
    """Canlı sistem yalnızca son mumları görür; özellikler aynı çıkmalı."""
    candles = two_coins()
    full = features.build_features(candles, 5)
    last_time = full["time"].max()
    recent = {c: f[f["open_time"] < last_time].tail(600)
              for c, f in candles.items()}
    live = features.build_features(recent, 5)
    columns = list(features.FEATURES)
    np.testing.assert_allclose(
        live[live["time"] == last_time][columns].to_numpy(float),
        full[full["time"] == last_time][columns].to_numpy(float), rtol=1e-6)


def run(highs, lows, closes, maker=False):
    pad = lambda first, values: np.array([first] + values, float)
    label, long_, short, complete = features.outcomes(
        pad(100, highs), pad(100, lows), pad(100, closes),
        np.array([0]), np.array([100.0]), np.array([0.01]), len(highs),
        maker=maker)
    unpack = lambda side: tuple(v[0] for v in side)
    return label[0], unpack(long_), unpack(short), complete[0]


def test_target_hit_first():
    label, long_, short, _ = run([100.5, 101.5], [99.5, 100], [100, 101])
    assert label == 1
    assert long_ == (0.01, 1, True)
    assert short == (-0.01, 1, False)


def test_both_in_same_bar_counts_as_loss_for_both_sides():
    label, long_, short, _ = run([102, 100], [98, 100], [100, 100])
    assert np.isnan(label)
    assert long_[0] == -0.01 and short[0] == -0.01


def test_timeout_uses_last_close():
    label, long_, short, _ = run([100.5, 100.6], [99.6, 99.8], [100, 100.4])
    assert np.isnan(label)
    np.testing.assert_allclose([long_[0], short[0]], [0.004, -0.004])
    assert long_[1] == 1


def test_maker_ignores_target_on_fill_bar():
    _, long_, _, _ = run([101.5, 100.2], [99.8, 99.9], [101, 100], maker=True)
    assert not long_[2] and long_[0] == 0.0


def test_labels_only_for_full_windows():
    candles = two_coins()
    table = features.add_labels(
        features.build_features(candles, 5), candles, 60)
    end = candles["ADA"]["open_time"].iloc[-1] + features.MINUTE
    assert (table["time"] + pd.Timedelta(minutes=60) <= end).all()
    assert (table["long_exit"] > table["time"]).all()
    assert (table["long_exit"] <= table["time"] + pd.Timedelta(minutes=60)).all()


def test_split_has_no_overlap():
    times = pd.date_range("2026-04-29", "2026-06-03", freq="5min", tz="UTC")
    table = pd.DataFrame({"time": times, "label": 1.0})
    past, test = train.split(table, "2026-05", 240)
    start = pd.Timestamp("2026-05-01", tz="UTC")
    assert past["time"].max() + pd.Timedelta(minutes=240) <= start
    assert test["time"].min() == start
    assert test["time"].max() + pd.Timedelta(minutes=240) <= pd.Timestamp(
        "2026-06-01", tz="UTC")


def test_calibration_only_learns_from_the_past():
    rng = np.random.default_rng(0)
    times = pd.date_range("2026-05-01", "2026-06-30", freq="h", tz="UTC")
    table = pd.DataFrame({"time": times, "p_lightgbm": rng.uniform(0.3, 0.7,
                                                                   len(times))})
    table["label"] = (rng.uniform(size=len(times))
                      < table["p_lightgbm"]).astype(float)
    first = calibrate.calibrate_by_month(table, ["2026-06"])
    changed = table.copy()
    june = changed["time"] >= pd.Timestamp("2026-06-01", tz="UTC")
    changed.loc[june, "label"] = 1 - changed.loc[june, "label"]
    second = calibrate.calibrate_by_month(changed, ["2026-06"])
    np.testing.assert_array_equal(first["p_calibrated"], second["p_calibrated"])
    with pytest.raises(ValueError):
        calibrate.calibrate_by_month(table, ["2026-05"])


def test_no_outcome_column_is_a_feature():
    assert not set(features.FEATURES) & (set(train.OUTCOME_COLUMNS) - {"coin"})
    assert set(config.VALIDATION_MONTHS).isdisjoint(config.HOLDOUT_MONTHS)
