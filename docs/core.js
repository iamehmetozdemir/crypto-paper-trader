// features.py ile aynı hesaplar. tests/test_web.py iki tarafı karşılaştırır.
const MINUTE = 60000;
const WINDOW = 241;

// Borsa yanıtını kapanmış, eksiksiz dakikalık mumlara çevirir.
export function cleanCandles(raw, now) {
  const byTime = new Map();
  for (const c of raw) {
    if (c.t + MINUTE <= now) {
      byTime.set(c.t, { t: c.t, o: +c.o, h: +c.h, l: +c.l, c: +c.c, v: +c.v, n: +c.n });
    }
  }
  const times = [...byTime.keys()].sort((a, b) => a - b);
  const out = [];
  for (let t = times[0]; t <= times[times.length - 1]; t += MINUTE) {
    const bar = byTime.get(t);
    if (bar) {
      out.push(bar);
    } else {
      // İşlem olmayan dakika: fiyat değişmedi, hacim sıfır.
      const last = out[out.length - 1].c;
      out.push({ t, o: last, h: last, l: last, c: last, v: 0, n: 0 });
    }
  }
  return out;
}

const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;

function std(a) {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
}

function coinFeatures(bars) {
  const close = bars.map((b) => b.c);
  const last = close.length - 1;
  const logs = close.map(Math.log);
  const one = logs.slice(1).map((x, i) => x - logs[i]);
  const tail = (a, n) => a.slice(a.length - n);
  const f = {};
  for (const n of [15, 60, 240]) f[`vol_${n}`] = std(tail(one, n));
  const scale = f.vol_240;
  for (const n of [1, 5, 15, 60, 240]) {
    f[`ret_${n}`] = (logs[last] - logs[last - n]) / (scale * Math.sqrt(n));
  }
  f.vol_ratio = f.vol_15 / scale;
  for (const n of [60, 240]) {
    f[`dist_${n}`] = (close[last] / mean(tail(close, n)) - 1) / scale;
    const bottom = Math.min(...tail(bars, n).map((b) => b.l));
    const top = Math.max(...tail(bars, n).map((b) => b.h));
    f[`pos_${n}`] = top === bottom ? 0.5 : (close[last] - bottom) / (top - bottom);
  }
  const volume = bars.map((b) => b.v);
  const trades = bars.map((b) => b.n);
  f.volume_5 = mean(tail(volume, 5)) / mean(tail(volume, 240));
  f.volume_60 = mean(tail(volume, 60)) / mean(tail(volume, 240));
  f.trades_5 = mean(tail(trades, 5)) / mean(tail(trades, 240));
  f.range_15 = mean(tail(bars, 15).map((b) => (b.h - b.l) / b.c)) / scale;
  f.close = close[last];
  return f;
}

// decision: karar anı (ms). Herhangi bir coinde veri eksikse null döner.
export function computeRows(candles, decision, model) {
  const rows = [];
  for (const [id, coin] of model.coins.entries()) {
    const bars = (candles[coin] || []).filter((b) => b.t < decision).slice(-WINDOW);
    if (bars.length < WINDOW || bars[bars.length - 1].t !== decision - MINUTE) return null;
    rows.push({ coin, coin_id: id, ...coinFeatures(bars) });
  }
  for (const n of [5, 15, 60]) {
    const market = mean(rows.map((r) => r[`ret_${n}`]));
    for (const r of rows) {
      r[`market_${n}`] = market;
      r[`relative_${n}`] = r[`ret_${n}`] - market;
    }
  }
  const date = new Date(decision);
  const angle = (2 * Math.PI * (date.getUTCHours() + date.getUTCMinutes() / 60)) / 24;
  for (const r of rows) {
    r.hour_sin = Math.sin(angle);
    r.hour_cos = Math.cos(angle);
  }
  const complete = rows.every((r) => model.features.every((name) => Number.isFinite(r[name])));
  return complete ? rows : null;
}

export function predict(model, row) {
  const values = model.features.map((name) => row[name]);
  let sum = 0;
  for (let node of model.trees) {
    while (Array.isArray(node)) {
      const [feature, threshold, left, right] = node;
      const x = values[feature];
      const goLeft = Array.isArray(threshold) ? threshold.includes(x) : x <= threshold;
      node = goLeft ? left : right;
    }
    sum += node;
  }
  return 1 / (1 + Math.exp(-sum));
}

export function roundTripCost(model, scenario) {
  if (scenario === "maker") return model.makerFee + model.takerFee + model.slippage;
  if (scenario === "free") return 0;
  return 2 * (model.takerFee + model.slippage);
}

// portfolio.py'deki expected_value ile aynı.
export function expectedValue(probability, barrier, cost) {
  const side = probability >= 0.5 ? 1 : -1;
  const win = Math.max(probability, 1 - probability);
  return { side, value: (2 * win - 1) * barrier - cost };
}
