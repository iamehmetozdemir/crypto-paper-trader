"""Betimleyici analiz: model neye bakıyor, maliyeti neden aşamıyor?

    python analyze.py              # doğrulama tahminleri üzerinde

Bu tablolar anlamak içindir. Buradaki eşiklere bakıp strateji seçmek, test
verisine uydurmak olur.
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import config

ROUND_TRIP = 2 * (config.TAKER_FEE + config.SLIPPAGE)


def by_confidence(table: pd.DataFrame, column: str = "p_lightgbm") -> pd.DataFrame:
    """En emin olunan dilimlerde maliyet öncesi ortalama getiri."""
    p = table[column].to_numpy()
    returns = np.where(p >= 0.5, table["long_ret"], table["short_ret"])
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    rows = []
    for share in (1.0, 0.1, 0.01, 0.001):
        chosen = order[:max(1, int(len(order) * share))]
        gross = returns[chosen].mean()
        rows.append({
            "dilim_%": share * 100, "sinyal": len(chosen),
            "brut_getiri_%": gross * 100,
            "net_taker_%": (gross - ROUND_TRIP) * 100,
        })
    return pd.DataFrame(rows)


def calibration(table: pd.DataFrame, column: str = "p_lightgbm",
                bins: int = 10) -> pd.DataFrame:
    """Model "%55" dediğinde gerçekten %55 mi yükseliyor?"""
    resolved = table.dropna(subset=["label"])
    groups = pd.qcut(resolved[column], bins, duplicates="drop")
    return resolved.groupby(groups, observed=True).agg(
        tahmin=(column, "mean"), gercek=("label", "mean"),
        adet=("label", "size")).reset_index(drop=True)


def importance() -> pd.DataFrame:
    booster = lgb.Booster(model_str=(config.MODEL_DIR / "model.txt").read_text(
        encoding="utf-8"))
    gain = booster.feature_importance(importance_type="gain")
    return pd.DataFrame({
        "ozellik": booster.feature_name(), "pay_%": gain / gain.sum() * 100,
    }).sort_values("pay_%", ascending=False, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    name = "holdout" if args.holdout else "validation"
    horizon = json.loads((config.MODEL_DIR / "meta.json").read_text(
        encoding="utf-8"))["horizon"]
    table = pd.read_parquet(
        config.PREDICTION_DIR / f"{name}_{horizon}.parquet")
    outputs = {
        f"confidence_{name}": by_confidence(table),
        f"calibration_{name}": calibration(table),
        "importance": importance(),
    }
    print(f"Süre: {horizon} dk, taker gidiş-dönüş maliyeti: %{ROUND_TRIP * 100:.2f}")
    for key, frame in outputs.items():
        frame.to_csv(config.RESULT_DIR / f"{key}.csv", index=False)
        print(f"\n== {key} ==")
        print(frame.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
