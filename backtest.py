"""Walk-forward tahminleriyle sahte para backtest'i.

    python backtest.py              # doğrulama ayları
    python backtest.py --holdout    # saklanan aylar (önce train.py --holdout)

Varsayımlar README'de. En önemlileri: fonlama ücreti yok, emir defteri
derinliği yok, hedef/zarar fiyatından tam dolum.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from portfolio import Portfolio

RANDOM_RUNS = 20
SKIP_REASONS = ["dolmayan", "korelasyon", "ayni_yon", "yer_yok", "coin_acik",
                "kucuk_emir"]


@dataclass
class Scenario:
    name: str
    entry_fee: float
    target_fee: float    # hedefe değince çıkış ücreti
    other_fee: float     # zarar durdurma ve süre dolumu
    entry_slip: float
    target_slip: float
    other_slip: float
    maker: bool = False

    @property
    def filter_cost(self) -> float:
        """İşlem açmadan önce varsayılan gidiş-dönüş maliyeti."""
        return (self.entry_fee + self.entry_slip
                + self.other_fee + self.other_slip)


TAKER = Scenario("taker", config.TAKER_FEE, config.TAKER_FEE, config.TAKER_FEE,
                 config.SLIPPAGE, config.SLIPPAGE, config.SLIPPAGE)
MAKER = Scenario("maker", config.MAKER_FEE, config.MAKER_FEE, config.TAKER_FEE,
                 0.0, 0.0, config.SLIPPAGE, maker=True)
# Gerçekçi değildir; yalnızca maliyetin etkisini göstermek için.
FREE = Scenario("maliyetsiz", 0, 0, 0, 0, 0, 0)
SCENARIOS = [TAKER, MAKER, FREE]


def simulate(table: pd.DataFrame, probability: np.ndarray, scenario: Scenario):
    """Zaman sırasıyla ilerler. (özet, işlemler, bakiye eğrisi) döndürür."""
    prices = table.pivot(index="time", columns="coin", values="close").sort_index()
    coins = list(prices.columns)
    column = {coin: i for i, coin in enumerate(coins)}
    values = prices.to_numpy()
    returns = np.full_like(values, np.nan)
    returns[1:] = values[1:] / values[:-1] - 1

    edge = (np.abs(2 * probability - 1) * table["barrier"].to_numpy()
            - scenario.filter_cost)
    picked = table.assign(
        side=np.where(probability >= 0.5, 1, -1), ev=edge)[edge > 0]
    candidates = defaultdict(list)
    for item in picked.sort_values(
            ["time", "ev"], ascending=[True, False]).itertuples():
        candidates[item.time].append(item)

    portfolio = Portfolio()
    pending: dict[str, dict] = {}      # coin -> kapanışta ne olacağı
    trades, curve = [], []
    counts = dict.fromkeys(["aday", *SKIP_REASONS], 0)
    last_prices: dict[str, float] = {}

    def settle(until):
        due = sorted((c for c in pending if pending[c]["exit"] <= until),
                     key=lambda c: pending[c]["exit"])
        for coin in due:
            result = pending.pop(coin)
            fee = scenario.target_fee if result["won"] else scenario.other_fee
            slip = scenario.target_slip if result["won"] else scenario.other_slip
            trade = portfolio.close(coin, result["ret"], fee, slip)
            trades.append({**trade, "closed": result["exit"]})

    for step, now in enumerate(prices.index):
        settle(now)
        last_prices.update(
            (c, v) for c, v in zip(coins, values[step]) if v == v)
        group = candidates.get(now)
        if group:
            matrix = None

            def correlation(first, second):
                """Son 24 saatin korelasyonu; yalnızca geçmiş fiyatlardan."""
                nonlocal matrix
                if matrix is None:
                    window = returns[max(
                        1, step - config.CORRELATION_STEPS + 1):step + 1]
                    window = window[~np.isnan(window).any(axis=1)]
                    matrix = (np.corrcoef(window, rowvar=False)
                              if len(window) >= 30
                              else np.full((len(coins),) * 2, np.nan))
                return matrix[column[first], column[second]]

            for item in group:
                counts["aday"] += 1
                reason = portfolio.blocked(
                    item.coin, item.side, last_prices, correlation)
                if reason:
                    counts[reason] += 1
                    continue
                prefix = "long" if item.side > 0 else "short"
                if scenario.maker:
                    if not getattr(item, f"maker_{prefix}_filled"):
                        counts["dolmayan"] += 1
                        continue
                    prefix = f"maker_{prefix}"
                # Getiri hesabı doğru giriş fiyatını zaten kullanıyor; buradaki
                # fiyat yalnızca açık pozisyonu değerlemek için.
                portfolio.open(
                    item.coin, item.side, item.close, item.barrier, now,
                    getattr(item, f"{prefix}_exit"), last_prices,
                    scenario.entry_fee, scenario.entry_slip)
                pending[item.coin] = {
                    "exit": getattr(item, f"{prefix}_exit"),
                    "ret": getattr(item, f"{prefix}_ret"),
                    "won": getattr(item, f"{prefix}_won"),
                }
        curve.append((now, portfolio.equity(last_prices)))

    if pending:
        end = max(p["exit"] for p in pending.values())
        settle(end)
        curve.append((end, portfolio.cash))

    curve = pd.DataFrame(curve, columns=["time", "equity"])
    trades = pd.DataFrame(trades)
    peak = curve["equity"].cummax().clip(lower=config.START_EQUITY)
    summary = {
        "senaryo": scenario.name,
        "son_bakiye": portfolio.cash,
        "getiri_%": (portfolio.cash / config.START_EQUITY - 1) * 100,
        "en_buyuk_dusus_%": (1 - curve["equity"] / peak).max() * 100,
        "islem": len(trades),
        "kazanma_%": (trades["net"] > 0).mean() * 100 if len(trades) else np.nan,
        "brut_kar": trades["gross"].sum() if len(trades) else 0.0,
        "ucret": portfolio.fees,
        "kayma": trades["slippage"].sum() if len(trades) else 0.0,
        **counts,
    }
    return summary, trades, curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    name = "holdout" if args.holdout else "validation"
    config.RESULT_DIR.mkdir(exist_ok=True)

    rows = []
    for horizon in config.HORIZONS:
        table = pd.read_parquet(
            config.PREDICTION_DIR / f"{name}_{horizon}.parquet")
        for scenario in SCENARIOS:
            for model in ("lightgbm", "lojistik"):
                p = table[f"p_{model}"].to_numpy()
                summary, trades, curve = simulate(table, p, scenario)
                rows.append({"sure_dk": horizon, "model": model, **summary})
                tag = f"{name}_{horizon}_{model}_{scenario.name}"
                curve.to_csv(config.RESULT_DIR / f"equity_{tag}.csv", index=False)
                trades.to_csv(config.RESULT_DIR / f"trades_{tag}.csv", index=False)
            # Karşılaştırma: aynı olasılıklar rastgele satırlara dağıtılır.
            finals, counts = [], []
            for seed in range(RANDOM_RUNS):
                shuffled = np.random.default_rng(seed).permutation(
                    table["p_lightgbm"].to_numpy())
                summary, _, _ = simulate(table, shuffled, scenario)
                finals.append(summary["son_bakiye"])
                counts.append(summary["islem"])
            median = float(np.median(finals))
            rows.append({
                "sure_dk": horizon, "model": "rastgele", "senaryo": scenario.name,
                "son_bakiye": median,
                "getiri_%": (median / config.START_EQUITY - 1) * 100,
                "islem": int(np.median(counts)),
                "alt_5": float(np.quantile(finals, 0.05)),
                "ust_95": float(np.quantile(finals, 0.95)),
            })
            print(f"  {horizon} dk, {scenario.name} tamam", flush=True)
    report = pd.DataFrame(rows)
    report.to_csv(config.RESULT_DIR / f"backtest_{name}.csv", index=False)
    columns = ["sure_dk", "model", "senaryo", "son_bakiye", "alt_5", "ust_95",
               "en_buyuk_dusus_%", "islem", "kazanma_%", "brut_kar", "ucret"]
    print(f"İşlem yapmamak: {config.START_EQUITY:.2f}")
    print(report[columns].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
