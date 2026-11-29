import { cleanCandles, computeRows, predict, roundTripCost, expectedValue } from "./core.js";

const API = "https://api.hyperliquid.xyz/info";
const MINUTE = 60000;

const TEXT = {
  en: {
    tagline: "Can a short-term price model beat trading fees? Watch it decide on live data.",
    notice: "Learning project with fake money. The page starts with trading costs set to zero. With real fees (Taker or Maker) this setup lost money in backtests, so this is not advice.",
    costLabel: "Trading costs:",
    free: "No costs",
    costNote: (c) => `a trade must expect more than ${c} to be worth opening`,
    liveTitle: "Live decisions",
    liveHelp: "The model runs in your browser on public Hyperliquid data. P(up) is the chance the price hits the upper target before the lower one, within 4 hours. A decision is made every 5 minutes.",
    coin: "Coin", price: "Price", probability: "P(up)", target: "Target",
    expected: "Expected net", decision: "Decision",
    loading: "Loading market data…",
    status: (t) => `decision of ${t} (your time)`,
    waiting: "Waiting for complete market data…",
    failed: "Could not reach Hyperliquid. Retrying in a minute.",
    long: "▲ would go long", short: "▼ would go short", none: "– no trade",
    summary: (n, total) => n === 0
      ? `None of the ${total} coins is worth trading at this cost.`
      : `${n} of ${total} coins pass the cost filter. The real simulation also limits how many positions can be open.`,
    pastTitle: "What happened in the past",
    pastHelp: "Backtest balance starting from $150. Each month was predicted by a model trained only on earlier data. September–October was kept aside until the end.",
    validation: "May–Aug 2026", holdout: "Sep–Oct 2026",
    freeWarning: "Without costs is not realistic: it only shows how much the fees change the result. Random trades can end above $150 here too.",
    lightgbm: "LightGBM", lojistik: "Logistic regression", nothing: "Doing nothing",
    random: "Random trades (median)",
    tableView: "Show as table", date: "Date",
    footer: "Training data: Binance 1-minute candles, November 2025 – October 2026. Live data: Hyperliquid public API. No wallet, no keys, no tracking.",
  },
  tr: {
    tagline: "Kısa vadeli fiyat modeli komisyonu aşabilir mi? Canlı veride nasıl karar verdiğini izle.",
    notice: "Sahte parayla yapılan bir öğrenme projesi. Sayfa, işlem maliyeti sıfır varsayılarak açılır. Gerçek komisyonla (Taker ya da Maker) bu kurulum geçmiş testlerde para kaybetti; yatırım tavsiyesi değildir.",
    costLabel: "İşlem maliyeti:",
    free: "Maliyetsiz",
    costNote: (c) => `işlemin açılmaya değmesi için beklentisi ${c} üstünde olmalı`,
    liveTitle: "Canlı kararlar",
    liveHelp: "Model, Hyperliquid'in herkese açık verisiyle senin tarayıcında çalışıyor. P(yukarı): fiyatın 4 saat içinde alt hedeften önce üst hedefe değme olasılığı. 5 dakikada bir karar verilir.",
    coin: "Coin", price: "Fiyat", probability: "P(yukarı)", target: "Hedef",
    expected: "Beklenen net", decision: "Karar",
    loading: "Piyasa verisi yükleniyor…",
    status: (t) => `${t} kararı (senin saatin)`,
    waiting: "Piyasa verisinin tamamlanması bekleniyor…",
    failed: "Hyperliquid'e ulaşılamadı. Bir dakika sonra tekrar denenecek.",
    long: "▲ long açardı", short: "▼ short açardı", none: "– işlem yok",
    summary: (n, total) => n === 0
      ? `Bu maliyette ${total} coinin hiçbiri işleme değmiyor.`
      : `${total} coinin ${n} tanesi maliyet filtresini geçiyor. Gerçek simülasyon açık pozisyon sayısını da sınırlar.`,
    pastTitle: "Geçmişte ne oldu",
    pastHelp: "150 dolarla başlayan backtest bakiyesi. Her ay yalnızca önceki veriyle eğitilen modelle tahmin edildi. Eylül–Ekim sona saklandı.",
    validation: "May–Ağu 2026", holdout: "Eyl–Eki 2026",
    freeWarning: "Maliyetsiz senaryo gerçekçi değil; yalnızca komisyonun sonucu ne kadar değiştirdiğini gösteriyor. Burada rastgele işlemler de 150 doların üstünde bitebiliyor.",
    lightgbm: "LightGBM", lojistik: "Lojistik regresyon", nothing: "Hiçbir şey yapmamak",
    random: "Rastgele işlem (medyan)",
    tableView: "Tablo olarak göster", date: "Tarih",
    footer: "Eğitim verisi: Binance 1 dakikalık mumlar, Kasım 2025 – Ekim 2026. Canlı veri: Hyperliquid açık API. Cüzdan, anahtar ve takip yok.",
  },
};

const SERIES = [
  { key: "lightgbm", color: "var(--series-1)" },
  { key: "lojistik", color: "var(--series-2)" },
  { key: "nothing", color: "var(--baseline)", dashed: true },
];

const state = {
  language: navigator.language.startsWith("tr") ? "tr" : "en",
  scenario: "free",
  period: "validation",
  model: null,
  results: null,
  decision: null,
  rows: null,
  status: "loading",
};

const $ = (selector) => document.querySelector(selector);
const t = () => TEXT[state.language];
const locale = () => (state.language === "tr" ? "tr-TR" : "en-US");
const number = (x, digits) => x.toLocaleString(locale(), {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
// Türkçede işaret yüzde simgesinden önce gelir: -%0,09
const percent = (x, digits = 2) => {
  const size = number(Math.abs(x) * 100, digits);
  return `${x < 0 ? "-" : ""}${state.language === "tr" ? `%${size}` : `${size}%`}`;
};
const money = (x) => `$${number(x, 2)}`;

function element(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  node.append(...children);
  return node;
}

async function info(body) {
  const response = await fetch(API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function refresh() {
  const { model } = state;
  try {
    // Bilgisayar saati kayabildiği için borsanın saati kullanılır.
    const now = (await info({ type: "l2Book", coin: model.coins[0] })).time;
    const step = model.stride * MINUTE;
    const latest = Math.floor(now / step) * step;
    if (latest !== state.decision) {
      const entries = await Promise.all(model.coins.map(async (coin) => {
        const raw = await info({
          type: "candleSnapshot",
          req: { coin, interval: "1m", startTime: now - 300 * MINUTE, endTime: now },
        });
        return [coin, cleanCandles(raw, now)];
      }));
      const rows = computeRows(Object.fromEntries(entries), latest, model);
      if (rows) {
        state.decision = latest;
        state.rows = rows.map((r) => ({
          coin: r.coin,
          price: r.close,
          p: predict(model, r),
          barrier: model.barrierK * r.vol_240 * Math.sqrt(model.horizon),
        }));
      }
    }
    state.status = state.rows ? "ready" : "waiting";
  } catch (error) {
    console.error(error);
    state.status = "failed";
  }
  renderLive();
}

function renderLive() {
  const body = $("#signals");
  const cost = roundTripCost(state.model, state.scenario);
  $("#cost-note").textContent = t().costNote(percent(cost));
  $("#status").textContent = state.status === "ready"
    ? t().status(new Date(state.decision).toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" }))
    : t()[state.status];
  body.replaceChildren();
  $("#summary").textContent = "";
  if (!state.rows) return;
  let open = 0;
  const ranked = state.rows
    .map((r) => ({ ...r, ...expectedValue(r.p, r.barrier, cost) }))
    .sort((a, b) => b.value - a.value);
  for (const r of ranked) {
    const trade = r.value > 0;
    if (trade) open += 1;
    const fill = element("span", { className: "fill" });
    // Çubuk %50'den başlar; %35-%65 aralığı tüm genişliği kaplar.
    const reach = Math.max(-50, Math.min(50, ((r.p - 0.5) / 0.15) * 50));
    fill.style.left = `${50 + Math.min(reach, 0)}%`;
    fill.style.width = `${Math.abs(reach)}%`;
    const digits = r.price < 1 ? 5 : 2;
    body.append(element("tr", {}, [
      element("td", { textContent: r.coin }),
      element("td", { className: "num", textContent: number(r.price, digits) }),
      element("td", {}, [element("div", { className: "meter" }, [
        element("span", { className: "track" }, [fill]),
        element("span", { textContent: percent(r.p, 1) }),
      ])]),
      element("td", { className: "num", textContent: `±${percent(r.barrier)}` }),
      element("td", { className: "num", textContent: `${r.value > 0 ? "+" : ""}${percent(r.value, 3)}` }),
      element("td", {}, [element("span", {
        className: trade ? "chip open" : "chip",
        textContent: trade ? (r.side > 0 ? t().long : t().short) : t().none,
      })]),
    ]));
  }
  $("#summary").textContent = t().summary(open, ranked.length);
}

function currentSeries() {
  const key = state.scenario === "free" ? "maliyetsiz" : state.scenario;
  const data = state.results.periods[state.period][key];
  return {
    data,
    values: { ...data, nothing: data.dates.map(() => state.results.start) },
  };
}

function renderPast() {
  const { data, values } = currentSeries();
  $("#free-warning").hidden = state.scenario !== "free";
  const stat = (label, value, note = "") => element("div", { className: "stat" }, [
    element("span", { textContent: label }),
    element("strong", { textContent: value }),
    element("span", { textContent: note }),
  ]);
  $("#stats").replaceChildren(
    stat(t().nothing, money(state.results.start)),
    stat(t().lightgbm, money(data.final.lightgbm)),
    stat(t().lojistik, money(data.final.lojistik)),
    stat(t().random, money(data.random.median),
      `5–95%: ${money(data.random.low)} – ${money(data.random.high)}`),
  );
  $("#legend").replaceChildren(...SERIES.map((s) => {
    const mark = element("i");
    mark.style.background = s.dashed
      ? `repeating-linear-gradient(90deg, ${s.color} 0 5px, transparent 5px 8px)` : s.color;
    return element("span", {}, [mark, t()[s.key]]);
  }));
  drawChart(data.dates, values);
  const head = element("tr", {}, [
    element("th", { textContent: t().date }),
    ...SERIES.slice(0, 2).map((s) => element("th", { className: "num", textContent: t()[s.key] })),
  ]);
  const rows = data.dates.map((date, i) => element("tr", {}, [
    element("td", { textContent: date }),
    ...SERIES.slice(0, 2).map((s) => element("td", { className: "num", textContent: money(values[s.key][i]) })),
  ]));
  $("#data-table").replaceChildren(element("table", {}, [
    element("thead", {}, [head]), element("tbody", {}, rows),
  ]));
}

function drawChart(dates, values) {
  const host = $("#chart");
  const width = Math.max(host.clientWidth, 280);
  const height = 280;
  const pad = { left: 44, right: 12, top: 12, bottom: 26 };
  const all = SERIES.flatMap((s) => values[s.key]);
  const low = Math.floor(Math.min(...all) / 25) * 25;
  const high = Math.ceil(Math.max(...all) / 25) * 25;
  const x = (i) => pad.left + (i / (dates.length - 1)) * (width - pad.left - pad.right);
  const y = (v) => pad.top + ((high - v) / (high - low || 1)) * (height - pad.top - pad.bottom);
  const svg = (tag, attrs) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  };
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": t().pastTitle });
  const step = high - low > 100 ? 50 : 25;
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) {
    root.append(svg("line", { x1: pad.left, x2: width - pad.right, y1: y(v), y2: y(v), stroke: "var(--line)" }));
    const label = svg("text", { x: pad.left - 8, y: y(v) + 4, "text-anchor": "end" });
    label.textContent = `$${v}`;
    root.append(label);
  }
  dates.forEach((date, i) => {
    if (!date.endsWith("-01")) return;
    const label = svg("text", { x: x(i), y: height - 8, "text-anchor": i === 0 ? "start" : "middle" });
    label.textContent = new Date(`${date}T00:00:00Z`).toLocaleDateString(locale(), { month: "short", timeZone: "UTC" });
    root.append(label);
  });
  for (const s of [...SERIES].reverse()) {
    root.append(svg("polyline", {
      points: values[s.key].map((v, i) => `${x(i)},${y(v)}`).join(" "),
      fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round",
      ...(s.dashed ? { "stroke-dasharray": "5 4" } : {}),
    }));
  }
  const cross = svg("line", { y1: pad.top, y2: height - pad.bottom, stroke: "var(--baseline)", visibility: "hidden" });
  root.append(cross);
  const tooltip = element("div", { className: "tooltip", hidden: true });
  const hide = () => { tooltip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  root.addEventListener("pointerleave", hide);
  root.addEventListener("pointermove", (event) => {
    const box = root.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * width;
    const i = Math.round(((px - pad.left) / (width - pad.left - pad.right)) * (dates.length - 1));
    if (i < 0 || i >= dates.length) return hide();
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    cross.setAttribute("visibility", "visible");
    tooltip.hidden = false;
    tooltip.replaceChildren(
      element("strong", { textContent: dates[i] }),
      ...SERIES.map((s) => element("div", { textContent: `${t()[s.key]}: ${money(values[s.key][i])}` })),
    );
    const left = (x(i) / width) * box.width;
    tooltip.style.left = `${left > box.width / 2 ? left - tooltip.offsetWidth - 10 : left + 10}px`;
  });
  host.replaceChildren(root, tooltip);
}

function renderAll() {
  document.documentElement.lang = state.language;
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t()[node.dataset.i18n];
  }
  for (const group of ["language", "scenario", "period"]) {
    for (const button of document.querySelectorAll(`#${group} button`)) {
      button.setAttribute("aria-pressed", String(button.dataset.value === state[group]));
    }
  }
  if (!state.model) return;
  renderLive();
  renderPast();
}

async function start() {
  for (const group of ["language", "scenario", "period"]) {
    $(`#${group}`).addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      state[group] = button.dataset.value;
      renderAll();
    });
  }
  renderAll();
  const load = async (name) => (await fetch(`data/${name}.json`)).json();
  [state.model, state.results] = await Promise.all([load("model"), load("results")]);
  renderAll();
  window.addEventListener("resize", renderPast);
  await refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, MINUTE / 2);
}

start();
