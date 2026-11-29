"""Sonuç paneli.

    streamlit run dashboard.py
"""
import json

import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="Crypto Paper Trader", layout="wide")
st.title("Crypto Paper Trader")
st.caption("Sahte para ile eğitim projesi. Hiçbir yere emir gönderilmez; "
           "yatırım tavsiyesi değildir.")

PERIODS = {"Doğrulama (May–Ağu 2026)": "validation",
           "Saklanan dönem (Eyl–Eki 2026)": "holdout"}


def read(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


period = st.sidebar.radio("Dönem", list(PERIODS))
horizon = st.sidebar.selectbox(
    "En uzun pozisyon süresi (dk)", config.HORIZONS,
    index=len(config.HORIZONS) - 1)
name = PERIODS[period]

results_tab, model_tab, paper_tab = st.tabs(
    ["Backtest", "Model", "Canlı paper trading"])

with results_tab:
    report = read(config.RESULT_DIR / f"backtest_{name}.csv")
    if report is None:
        st.info("Sonuç yok. Önce train.py ve backtest.py çalıştırın.")
    else:
        report = report[report["sure_dk"] == horizon]
        scenario = st.radio(
            "Maliyet senaryosu", ["taker", "maker", "maliyetsiz"],
            horizontal=True)
        rows = report[report["senaryo"] == scenario].set_index("model")
        columns = st.columns(4)
        columns[0].metric("İşlem yapmamak", f"${config.START_EQUITY:.2f}")
        for column, model in zip(columns[1:], ["lightgbm", "lojistik", "rastgele"]):
            if model in rows.index:
                row = rows.loc[model]
                column.metric(model, f"${row['son_bakiye']:.2f}",
                              f"{row['getiri_%']:+.1f}%")
        if scenario == "maliyetsiz":
            st.warning("Maliyetsiz senaryo gerçekçi değildir; yalnızca "
                       "komisyonun etkisini gösterir.")
        curves = {}
        for model in ("lightgbm", "lojistik"):
            curve = read(
                config.RESULT_DIR
                / f"equity_{name}_{horizon}_{model}_{scenario}.csv",
                parse_dates=["time"])
            if curve is not None:
                curves[model] = curve.set_index("time")["equity"].resample(
                    "1h").last()
        if curves:
            st.subheader("Bakiye eğrisi")
            frame = pd.DataFrame(curves)
            frame["işlem yok"] = config.START_EQUITY
            st.line_chart(frame, y_label="dolar")
        st.subheader("Ayrıntılar")
        st.dataframe(rows.drop(columns=["sure_dk", "senaryo"]).round(2))
        st.caption("“rastgele”: 20 denemenin medyanı; alt_5 ve ust_95 sonuçların "
                   "ne kadar şansa bağlı olduğunu gösterir.")

with model_tab:
    metrics = read(config.RESULT_DIR / f"model_{name}.csv")
    if metrics is None:
        st.info("Model sonucu yok.")
    else:
        metrics = metrics[metrics["sure_dk"] == horizon]
        st.subheader("Aylara göre AUC (0,50 = yazı tura)")
        st.bar_chart(metrics.pivot(index="ay", columns="model", values="auc") - 0.5,
                     stack=False, y_label="AUC − 0,50")
        st.dataframe(metrics.drop(columns="sure_dk").round(4), hide_index=True)
    st.caption("Aşağıdaki tablolar yalnızca seçilen son model süresi içindir.")
    for title, file in (
        ("Güven dilimlerine göre getiri", f"confidence_{name}.csv"),
        ("Kalibrasyon: tahmin ve gerçekleşen", f"calibration_{name}.csv"),
        ("Kalibrasyon deneyi", "calibration_experiment.csv"),
        ("Özellik önemi", "importance.csv"),
    ):
        table = read(config.RESULT_DIR / file)
        if table is not None:
            st.subheader(title)
            st.dataframe(table.round(4), hide_index=True)

with paper_tab:
    no_costs = st.toggle("Komisyonsuz mod kayıtları (paper.py --no-costs)")
    paper_dir = config.PAPER_FREE_DIR if no_costs else config.PAPER_DIR
    state_path = paper_dir / "state.json"
    if not state_path.exists():
        st.info("Henüz kayıt yok. Çalıştırın: python paper.py")
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))["portfolio"]
        equity = read(paper_dir / "equity.csv", parse_dates=["time"])
        columns = st.columns(3)
        if equity is not None:
            columns[0].metric("Sahte bakiye", f"${equity['equity'].iloc[-1]:.2f}")
        columns[1].metric("Açık pozisyon", len(state["positions"]))
        columns[2].metric("Ödenen komisyon", f"${state['fees']:.2f}")
        if equity is not None:
            st.line_chart(equity.set_index("time")["equity"], y_label="dolar")
        if state["positions"]:
            st.subheader("Açık pozisyonlar")
            st.dataframe(pd.DataFrame(state["positions"]), hide_index=True)
        for title, file in (("Kapanan işlemler", "trades.csv"),
                            ("Son sinyaller", "signals.csv")):
            table = read(paper_dir / file)
            if table is not None:
                st.subheader(title)
                st.dataframe(table.tail(40).iloc[::-1], hide_index=True)
