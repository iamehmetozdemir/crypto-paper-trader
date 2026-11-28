"""Walk-forward eğitim: her ay, yalnızca öncesindeki veriyle tahmin edilir.

    python train.py                # doğrulama ayları (Mayıs-Ağustos 2026)
    python train.py --holdout      # en sona saklanan aylar (Eylül-Ekim 2026)
    python train.py --final 240    # canlı sistem için tüm veriyle model kaydet
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

PARAMS = {
    "objective": "binary", "learning_rate": 0.02, "num_leaves": 31,
    "min_data_in_leaf": 2000, "feature_fraction": 0.7,
    "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0,
    "seed": 42, "deterministic": True, "force_row_wise": True, "verbosity": -1,
}
ROUNDS = 200
OUTCOME_COLUMNS = (
    ["time", "coin", "close", "barrier", "label",
     "maker_long_filled", "maker_short_filled"]
    + [f"{s}_{f}" for s in ("long", "short", "maker_long", "maker_short")
       for f in ("ret", "won", "exit")]
)


def split(table: pd.DataFrame, month: str, horizon: int):
    """Eğitim: etiketi test ayından önce biten satırlar. Test: o ayın satırları."""
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    reach = table["time"] + pd.Timedelta(minutes=horizon)
    train = table[(reach <= start) & table["label"].notna()]
    test = table[(table["time"] >= start) & (reach <= end)]
    return train, test


def fit_lightgbm(train: pd.DataFrame) -> lgb.Booster:
    data = lgb.Dataset(train[features.FEATURES], label=train["label"],
                       categorical_feature=["coin_id"])
    return lgb.train(PARAMS, data, num_boost_round=ROUNDS)


def evaluate(test: pd.DataFrame, probability: np.ndarray, threshold: float,
             base_rate: float) -> dict:
    resolved = test["label"].notna().to_numpy()
    label = test["label"].to_numpy()[resolved]
    chosen = np.abs(probability - 0.5) >= threshold
    returns = np.where(probability > 0.5, test["long_ret"], test["short_ret"])
    return {
        "auc": roc_auc_score(label, probability[resolved]),
        "logloss": log_loss(label, probability[resolved]),
        "logloss_sabit": log_loss(label, np.full(len(label), base_rate)),
        "sinyal_sayisi": int(chosen.sum()),
        # Maliyetsiz ortalama getiri, yüzde.
        "sinyal_brut_%": returns[chosen].mean() * 100 if chosen.any() else np.nan,
    }


def walk_forward(table: pd.DataFrame, months: list[str], horizon: int):
    rows, predictions = [], []
    for month in months:
        train, test = split(table, month, horizon)
        base_rate = train["label"].mean()
        booster = fit_lightgbm(train)
        logistic = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        logistic.fit(train[features.FEATURES], train["label"])
        models = {
            "lightgbm": lambda x, m=booster: m.predict(x),
            "lojistik": lambda x, m=logistic: m.predict_proba(x)[:, 1],
        }
        out = test[OUTCOME_COLUMNS].copy()
        for name, predict in models.items():
            # "En güçlü %1" eşiği eğitimden alınır, testten değil.
            strength = np.abs(predict(train[features.FEATURES]) - 0.5)
            probability = predict(test[features.FEATURES])
            out[f"p_{name}"] = probability
            rows.append({
                "sure_dk": horizon, "ay": month, "model": name,
                "egitim": len(train), "test": len(test),
                "sonuclanan_%": test["label"].notna().mean() * 100,
                **evaluate(test, probability, np.quantile(strength, 0.99),
                           base_rate),
            })
        # Basit kural: son 15 dakika yükseldiyse yükselir.
        resolved = test["label"].notna()
        rows.append({
            "sure_dk": horizon, "ay": month, "model": "momentum_kurali",
            "egitim": len(train), "test": len(test),
            "sonuclanan_%": resolved.mean() * 100,
            "auc": roc_auc_score(test.loc[resolved, "label"],
                                 test.loc[resolved, "ret_15"]),
        })
        predictions.append(out)
        print(f"  {horizon} dk, {month} tamam", flush=True)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def save_final(table: pd.DataFrame, horizon: int) -> None:
    train = table[table["label"].notna()]
    config.MODEL_DIR.mkdir(exist_ok=True)
    # Model metin olarak yazılır; Windows'ta Türkçe yollar sorun çıkarmaz.
    (config.MODEL_DIR / "model.txt").write_text(
        fit_lightgbm(train).model_to_string(), encoding="utf-8")
    meta = {"horizon": horizon, "features": list(features.FEATURES),
            "trained_until": str(train["time"].max()), "rows": len(train)}
    (config.MODEL_DIR / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(meta["trained_until"], "tarihine kadar", len(train), "satırla kaydedildi")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--final", type=int, choices=config.HORIZONS)
    args = parser.parse_args()

    candles = features.load_candles()
    print("Özellikler hesaplanıyor ...", flush=True)
    base = features.build_features(candles, config.STRIDE_MINUTES)

    if args.final:
        save_final(features.add_labels(base, candles, args.final), args.final)
        return

    name = "holdout" if args.holdout else "validation"
    months = config.HOLDOUT_MONTHS if args.holdout else config.VALIDATION_MONTHS
    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULT_DIR.mkdir(exist_ok=True)
    reports = []
    for horizon in config.HORIZONS:
        table = features.add_labels(base, candles, horizon)
        report, predictions = walk_forward(table, months, horizon)
        reports.append(report)
        predictions.to_parquet(
            config.PREDICTION_DIR / f"{name}_{horizon}.parquet", index=False)
    report = pd.concat(reports, ignore_index=True)
    report.to_csv(config.RESULT_DIR / f"model_{name}.csv", index=False)
    summary = report.groupby(["sure_dk", "model"])[
        ["auc", "logloss", "logloss_sabit", "sinyal_sayisi", "sinyal_brut_%"]
    ].mean()
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
