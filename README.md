# Crypto Paper Trader

**English** · [Türkçe](README.tr.md)

**[Live demo](https://iamehmetozdemir.github.io/crypto-paper-trader/)**: the model runs in your browser on live data. The page
opens with trading costs set to zero; switch to Taker or Maker to see what fees
do.

I saw posts about trading bots turning $150 into thousands in a few hours and
wanted to check the idea myself: can a model that predicts short-term price moves
actually make money once you pay the fees? Everything here uses fake money. No
wallet, no API keys, no orders sent anywhere.

**Short answer: not with this setup.** The model is slightly better than a coin
flip (AUC around 0.52), but after trading costs it ends up worse than doing
nothing.

This is a learning project, not financial advice. Code comments, console output
and the dashboard are in Turkish.

## How it works

1. Download one year of 1-minute candles for 8 coins (ADA, TRX, BNB, DOGE, BCH,
   NEAR, UNI, LTC) from Binance.
2. Every 5 minutes, build features from past candles only: returns, volatility,
   volume, where the price sits in its recent range, the market average and the
   time of day.
3. Ask: will the price touch the upper or the lower barrier first? The barriers
   get wider when the market is more volatile.
4. Train LightGBM (and logistic regression for comparison) month by month, always
   on data that comes before the month being predicted.
5. Open a fake position only if the expected return is bigger than the cost.
6. Run the same rules live on public Hyperliquid data.

| File | What it does |
|---|---|
| `download_history.py` | Downloads and checks the historical data |
| `record_orderbook.py` | Records the live order book and trades |
| `features.py` | Features and labels, shared by training and live |
| `train.py` | Month-by-month training |
| `portfolio.py` | Position size, fees, risk rules |
| `backtest.py` | Simulation with costs, plus a random baseline |
| `analyze.py`, `calibrate.py` | Looking into why it loses |
| `paper.py` | Live simulation |
| `dashboard.py` | Streamlit dashboard |
| `export_web.py`, `docs/` | Browser demo (the same model ported to JavaScript, checked by a test) |

## Running it

I used Python 3.13.

```bash
pip install -r requirements.txt
python -m pytest -q
python download_history.py --yes   # about 147 MB
python train.py
python backtest.py                 # took about 9 minutes on my machine
python train.py --holdout
python backtest.py --holdout
python train.py --final 240
python analyze.py
python analyze.py --holdout
python calibrate.py
python export_web.py               # refresh the demo files
```

Live simulation and dashboard:

```bash
python paper.py                    # add --no-costs to ignore fees
streamlit run dashboard.py
```

## Results

Positions last at most 240 minutes and each run starts with $150. I picked 240
minutes because it had the best average AUC on May–August 2026. September and
October were kept aside until the end.

| Model (AUC, 0.50 = coin flip) | May–Aug | Sep–Oct |
|---|---|---|
| LightGBM | 0.524 | 0.518 |
| Logistic regression | 0.511 | 0.514 |
| "If it went up, it keeps going up" | 0.505 | 0.509 |

Final balance (doing nothing = **$150.00**):

| Period | Costs | LightGBM | Logistic | Random: median (5%–95%) |
|---|---|---|---|---|
| May–Aug | taker | 76.30 | 49.83 | 46.28 (39.71–65.00) |
| May–Aug | maker | 79.57 | 78.53 | 63.62 (48.17–90.16) |
| May–Aug | no costs | 196.97 | 120.51 | 154.75 (109.71–194.52) |
| Sep–Oct | taker | 110.49 | 82.43 | 81.85 (60.88–97.14) |
| Sep–Oct | maker | 101.02 | 96.64 | 98.68 (75.41–116.87) |
| Sep–Oct | no costs | 176.19 | 128.25 | 152.03 (108.99–198.65) |

I tried 24 setups with costs (3 time limits, 2 models, 2 periods, 2 order
types). Only one finished above $150: the 15-minute logistic taker run in Sep–Oct
($152.93, 136 trades). The same setup lost money in May–August, so I don't count
it as evidence of anything.

## What I learned

- **Fees matter more than I expected.** In May–August the average signal earned
  0.014% before costs, while opening and closing a taker position costs 0.11%.
- **The model is overconfident.** When it said about 60%, it happened 54% of the
  time. So the "is this worth it?" filter opened too many trades.
- **More confidence did not mean more profit.** In Sep–Oct the most confident 1%
  of signals lost 0.12% on average, even before costs.
- **It leans on things other than price moves.** About 20% of the final model's
  gain comes from long-term volatility, 24% from the time of day and 12% from
  which coin it is. These may only hold for this particular period.
- **Beating random is not enough.** LightGBM beat the random baseline in the taker
  runs, but the random version also traded more and paid more fees, so not all of
  that gap is prediction skill. In the maker runs it stayed inside the random
  range.

### Calibration experiment

I rescaled the probabilities using only predictions from earlier months (so the
first period here is June–August).

| Period | Costs | Before | After | Trades |
|---|---|---|---|---|
| Jun–Aug | taker | 75.61 | 75.64 | 2640 → 1907 |
| Jun–Aug | maker | 76.62 | 83.82 | 2873 → 2357 |
| Sep–Oct | taker | 110.49 | 124.51 | 1876 → 875 |
| Sep–Oct | maker | 101.02 | 110.64 | 2027 → 1295 |

Fewer trades and the same or smaller losses, but still no profit. I added this
after seeing the Sep–Oct results, so those two rows are not independent evidence.

## Rules and costs

- At most 4 positions, at most 3 in the same direction, no second bet on a highly
  correlated coin, no leverage, no orders under $10 (a run that drops below $40
  therefore stops trading).
- Taker: 0.045% fee plus 0.01% slippage on each side. Maker: 0.015% fee, and an
  entry order only counts as filled if the price trades through it.
- If a candle touches both barriers, it counts as a loss.

## What is missing

- Funding fees are ignored.
- Training uses Binance data, the live simulation uses Hyperliquid.
- Stops fill exactly at their price, which is optimistic. Order book depth is not
  modelled.
- The expected return calculation ignores trades that close because time ran out.
- One year of data and six test months are not much.
- The recorded order book is not used by the model yet. It arrives with 5 levels
  per side about twice a second (without the `fast` option it came about every 12
  seconds).

Next things I'd like to try: order book features, longer history and testing new
ideas on months I haven't looked at.
