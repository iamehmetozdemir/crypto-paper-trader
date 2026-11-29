"""Tarayıcı demosu Python ile aynı sonucu veriyor mu?"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import config
import export_web
import features
import train
from test_model import random_candles

PARITY_SCRIPT = Path(__file__).with_name("web_parity.mjs")


@pytest.fixture(scope="module")
def setup():
    candles = {coin: random_candles(1500, seed=i)
               for i, coin in enumerate(config.COINS)}
    table = features.add_labels(
        features.build_features(candles, 5), candles, 60)
    labelled = table[table["label"].notna()]
    # Küçük veride ağaçların gerçekten dallanması için yaprak sınırı düşürülür.
    params = {**train.PARAMS, "min_data_in_leaf": 20}
    booster = train.lgb.train(
        params, train.lgb.Dataset(
            labelled[features.FEATURES], label=labelled["label"],
            categorical_feature=["coin_id"]), num_boost_round=30)
    return candles, booster, export_web.export_model(booster, 60)


def walk(node, values):
    while isinstance(node, list):
        feature, threshold, left, right = node
        value = values[feature]
        go_left = (value in threshold if isinstance(threshold, list)
                   else value <= threshold)
        node = left if go_left else right
    return node


def test_exported_trees_match_lightgbm(setup):
    candles, booster, model = setup
    rows = features.build_features(candles, 5)[features.FEATURES].tail(200)
    ours = [1 / (1 + math.exp(-sum(walk(t, v) for t in model["trees"])))
            for v in rows.to_numpy(float)]
    np.testing.assert_allclose(ours, booster.predict(rows), rtol=1e-10)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js kurulu değil")
def test_javascript_matches_python(setup):
    candles, booster, model = setup
    table = features.build_features(candles, 5)
    decision = table["time"].max()
    rows = table[table["time"] == decision]
    payload = {"decision": int(decision.timestamp() * 1000), "model": model,
               "candles": {coin: [
                   {"t": int(b.open_time.timestamp() * 1000), "o": b.open,
                    "h": b.high, "l": b.low, "c": b.close, "v": b.volume,
                    "n": int(b.trades)} for b in frame.itertuples()]
                   for coin, frame in candles.items()}}
    done = subprocess.run(
        ["node", str(PARITY_SCRIPT)], input=json.dumps(payload),
        capture_output=True, text=True, check=True)
    result = json.loads(done.stdout)
    assert [r["coin"] for r in result] == list(rows["coin"])
    np.testing.assert_allclose(
        [r["features"] for r in result],
        rows[features.FEATURES].to_numpy(float), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(
        [r["p"] for r in result], booster.predict(rows[features.FEATURES]),
        rtol=1e-9)
