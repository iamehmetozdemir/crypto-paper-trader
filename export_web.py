"""Tarayıcı demosunun kullandığı dosyaları üretir.

    python export_web.py      # docs/data/model.json ve results.json
"""
import json

import lightgbm as lgb
import pandas as pd

import config

WEB_DIR = config.ROOT / "docs" / "data"


def compact_tree(node: dict):
    """Yaprak: sayı. Dal: [özellik, eşik ya da kategori listesi, sol, sağ]."""
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["missing_type"] != "None":
        raise ValueError("demo eksik değerli ağaçları desteklemiyor")
    threshold = node["threshold"]
    if node["decision_type"] == "==":
        threshold = [int(x) for x in str(threshold).split("||")]
    return [node["split_feature"], threshold,
            compact_tree(node["left_child"]), compact_tree(node["right_child"])]


def export_model(booster: lgb.Booster, horizon: int) -> dict:
    dump = booster.dump_model()
    if not dump["objective"].startswith("binary"):
        raise ValueError("yalnızca ikili sınıflandırma")
    return {
        "features": dump["feature_names"],
        "coins": config.COINS,
        "horizon": horizon,
        "stride": config.STRIDE_MINUTES,
        "barrierK": config.BARRIER_K,
        "takerFee": config.TAKER_FEE,
        "makerFee": config.MAKER_FEE,
        "slippage": config.SLIPPAGE,
        "trees": [compact_tree(t["tree_structure"]) for t in dump["tree_info"]],
    }


def export_results(horizon: int) -> dict:
    """Günlük bakiye eğrileri ve son bakiyeler."""
    out = {"start": config.START_EQUITY, "horizon": horizon, "periods": {}}
    for period in ("validation", "holdout"):
        report = pd.read_csv(config.RESULT_DIR / f"backtest_{period}.csv")
        report = report[report["sure_dk"] == horizon]
        scenarios = {}
        for scenario in ("taker", "maker", "maliyetsiz"):
            curves = {}
            for model in ("lightgbm", "lojistik"):
                curve = pd.read_csv(
                    config.RESULT_DIR
                    / f"equity_{period}_{horizon}_{model}_{scenario}.csv",
                    parse_dates=["time"])
                curves[model] = curve.set_index("time")["equity"].resample(
                    "D").last().ffill()
            frame = pd.DataFrame(curves).ffill()
            rows = report[report["senaryo"] == scenario].set_index("model")
            random = rows.loc["rastgele"]
            scenarios[scenario] = {
                "dates": [d.strftime("%Y-%m-%d") for d in frame.index],
                **{m: frame[m].round(2).tolist() for m in curves},
                "final": {m: round(float(rows.loc[m, "son_bakiye"]), 2)
                          for m in curves},
                "random": {
                    "median": round(float(random["son_bakiye"]), 2),
                    "low": round(float(random["alt_5"]), 2),
                    "high": round(float(random["ust_95"]), 2)},
            }
        out["periods"][period] = scenarios
    return out


def main() -> None:
    meta = json.loads(
        (config.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_str=(config.MODEL_DIR / "model.txt").read_text(
        encoding="utf-8"))
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("model", export_model(booster, meta["horizon"])),
        ("results", export_results(meta["horizon"])),
    ):
        path = WEB_DIR / f"{name}.json"
        path.write_text(json.dumps(content, separators=(",", ":")),
                        encoding="utf-8")
        print(f"{path.name}: {path.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
