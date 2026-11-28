"""Deney: olasılıkları kalibre etmek backtest'i iyileştiriyor mu?

    python calibrate.py

Model en emin olduğu yerde fazla emin; beklenti filtresi bu yüzden gereğinden
çok işlem açıyor. Burada her ayın olasılıkları, YALNIZCA önceki ayların
örneklem dışı tahminleriyle düzeltilir (Platt ölçekleme).

Uyarı: bu deney saklanan dönemin sonuçları görüldükten SONRA eklendi. Saklanan
dönemdeki rakamlar bu yüzden bağımsız kanıt sayılmaz.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import backtest
import config

COLUMN = "p_lightgbm"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate_by_month(table: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    """months içindeki satırları, o aydan önceki satırlarla kalibre eder."""
    month = table["time"].dt.strftime("%Y-%m")
    parts = []
    for name in months:
        start = pd.Timestamp(f"{name}-01", tz="UTC")
        past = table[(table["time"] < start) & table["label"].notna()]
        if past.empty:
            raise ValueError(f"{name} için önceki tahmin yok")
        model = LogisticRegression(C=1e6).fit(
            logit(past[COLUMN].to_numpy()), past["label"])
        current = table[month == name].copy()
        current["p_calibrated"] = model.predict_proba(
            logit(current[COLUMN].to_numpy()))[:, 1]
        parts.append(current)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    horizon = json.loads((config.MODEL_DIR / "meta.json").read_text(
        encoding="utf-8"))["horizon"]
    table = pd.concat([
        pd.read_parquet(config.PREDICTION_DIR / f"{name}_{horizon}.parquet")
        for name in ("validation", "holdout")
    ], ignore_index=True)
    periods = {
        # İlk doğrulama ayının öncesi olmadığı için o ay dışarıda kalır.
        "validation": config.VALIDATION_MONTHS[1:],
        "holdout": config.HOLDOUT_MONTHS,
    }
    rows = []
    for period, months in periods.items():
        part = calibrate_by_month(table, months)
        for scenario in (backtest.TAKER, backtest.MAKER):
            for label, column in (("ham", COLUMN), ("kalibre", "p_calibrated")):
                summary, _, _ = backtest.simulate(
                    part, part[column].to_numpy(), scenario)
                rows.append({
                    "donem": period, "aylar": f"{months[0]}..{months[-1]}",
                    "olasilik": label,
                    **{k: summary[k] for k in (
                        "senaryo", "son_bakiye", "getiri_%",
                        "en_buyuk_dusus_%", "islem")},
                })
    report = pd.DataFrame(rows)
    config.RESULT_DIR.mkdir(exist_ok=True)
    report.to_csv(config.RESULT_DIR / "calibration_experiment.csv", index=False)
    print(f"Süre: {horizon} dk, başlangıç bakiyesi {config.START_EQUITY:.0f}")
    print(report.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
