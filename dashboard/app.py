"""The $10,000 Investment Challenge — interactive Streamlit dashboard.

Run from the project folder:   streamlit run dashboard/app.py
Uses only the saved real SPY data (data/processed/spy_processed.csv).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data_loader as dl, strategies as strat, simulation as sim  # noqa: E402

st.set_page_config(page_title="Can Mathematics Beat the Stock Market?", page_icon="📈", layout="wide")
st.markdown("""<style>
.stApp {background:#0B1F3A; color:#F8FAFC;}
h1,h2,h3,h4,p,label,span,div {color:#F8FAFC;}
[data-testid="stMetricValue"] {color:#F8FAFC;}
[data-testid="stSidebar"] {background:#10294D;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    return dl.load_data()


df = load()
st.title("📈 The $10,000 Investment Challenge")
st.caption("Math 105 – Statistics & Probability | Real SPY data from State Street Global Advisors (official NAV + dividends), 2015–2025. "
           "Historical results only — not a prediction and not investment advice.")

tab1, tab2, tab3 = st.tabs(["💵 Investment Challenge", "🌦️ Change the Market Conditions", "🎓 Professor's Probability Challenge"])

# ---------------- Bonus 1 ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Initial investment ($)", 100.0, 10_000_000.0, 10_000.0, step=500.0)
    period = c2.selectbox("Historical period", list(strat.PERIODS), index=2)
    choice = c3.radio("Strategy to highlight", ["Investor A – Buy & Hold", "Investor B – Moving Average", "Compare both"], index=2)
    s, e = strat.PERIODS[period]
    bt = strat.backtest(df, s, e, initial=amount)
    sm = strat.summarize(bt, initial=amount)
    A, B = sm.columns

    def card(col, who, label):
        col.metric(f"{label}: final value", f"${sm.loc['Final value ($)', who]:,.0f}",
                   f"{sm.loc['Total return (%)', who]:+.1f}% total return")
        col.metric("Max drawdown", f"{sm.loc['Max drawdown (%)', who]:.1f}%")
        col.metric("Days in cash", f"{int(sm.loc['Days in cash', who])} of {int(sm.loc['Trading days', who])}")

    m1, m2 = st.columns(2)
    if choice != "Investor B – Moving Average":
        card(m1, A, "Investor A")
    if choice != "Investor A – Buy & Hold":
        card(m2, B, "Investor B")

    chart = bt.set_index("Date")[["A_Value", "B_Value"]].rename(
        columns={"A_Value": "Investor A – Buy & Hold", "B_Value": "Investor B – Moving Average"})
    if choice == "Investor A – Buy & Hold":
        chart = chart.iloc[:, [0]]
    elif choice == "Investor B – Moving Average":
        chart = chart.iloc[:, [1]]
    st.subheader(f"Growth of ${amount:,.0f}, {period}")
    colors = {"Investor A – Buy & Hold": "#2563EB", "Investor B – Moving Average": "#F59E0B"}
    st.line_chart(chart, color=[colors[c] for c in chart.columns])

    st.subheader("Probability of losing money over one year (Monte Carlo, 1,000 simulations)")
    train = dl.study_returns(df, "training")
    paths = sim.simulate_normal(train.mean(), train.std(), initial=amount)
    stats_ = sim.summarize_paths(paths, initial=amount)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("P(lose money)", f"{stats_['prob_losing_money']*100:.1f}%")
    k2.metric("P(gain ≥ 10%)", f"{stats_['prob_gain_at_least_10pct']*100:.1f}%")
    k3.metric("5th percentile", f"${stats_['p5_$']:,.0f}")
    k4.metric("95th percentile", f"${stats_['p95_$']:,.0f}")
    st.caption("Model: daily return = mean + std × Z with mean and std from 2015–2022 SPY returns. "
               "A simplified model of uncertainty, not a forecast.")
    with st.expander("Show the trade log for Investor B"):
        ev = strat.signal_events(bt)
        st.dataframe(ev.style.format({"AdjClose": "${:,.2f}", "MA50": "${:,.2f}", "MA200": "${:,.2f}"}),
                     width="stretch")

# ---------------- Bonus 2 ----------------
with tab2:
    st.subheader("Same rule, three different markets")
    pc = strat.period_comparison(df, initial=10_000)
    pivot = pc.pivot(index="Period", columns="Investor", values="Total return (%)")
    st.bar_chart(pivot, color=["#2563EB", "#F59E0B"], stack=False)
    st.dataframe(pc.style.format({"Final value ($)": "${:,.0f}", "Total return (%)": "{:.1f}%",
                                  "Annualized std dev (%)": "{:.1f}%", "Max drawdown (%)": "{:.1f}%",
                                  "Sharpe ratio (rf = 0)": "{:.2f}"}), width="stretch", hide_index=True)
    st.info("2015–2019: a long, steady rise with short dips.  2020–2022: the COVID crash and the 2022 "
            "bear market.  2023–2025: a strong recovery with sharp but short sell-offs.  "
            "These are historical comparisons, not proof of how the rule will behave in the future.")

# ---------------- Bonus 3 ----------------
with tab3:
    st.subheader("🎓 The Professor's Probability Challenge")
    quiz = [
        ("If 60 out of 100 trading days have positive returns, what is the empirical probability of a positive return?",
         ["0.06", "0.40", "0.60", "1.67"], "0.60",
         "P(A) = favorable / total = 60 / 100 = 0.60, i.e. 60%."),
        ("What does a HIGH standard deviation of daily returns indicate?",
         ["Higher guaranteed profit", "Returns are more spread out — more risk", "The mean is negative", "The data are normal"],
         "Returns are more spread out — more risk",
         "Standard deviation measures spread around the mean. Larger spread = bigger ups and downs = more risk."),
        ("A hypothesis test gives p = 0.03 with α = 0.05. What does this suggest?",
         ["Accept H0 as true", "Reject H0: the result is statistically significant", "The strategy is guaranteed to win", "The sample is too small"],
         "Reject H0: the result is statistically significant",
         "p < α means data this extreme would be unlikely if H0 were true, so we reject H0. It does not prove anything with certainty."),
        ("What does the Monte Carlo simulation demonstrate?",
         ["The exact value of SPY next year", "The range and probabilities of possible outcomes under a model", "That losses are impossible", "That returns are normal"],
         "The range and probabilities of possible outcomes under a model",
         "It repeats a random experiment many times to show what could happen and how likely each outcome is — under the model's assumptions."),
        ("In our data, did daily returns follow the 68–95–99.7 rule exactly?",
         ["Yes, exactly", "No — more days near the mean AND more extreme days than the normal curve predicts", "No — returns were uniform", "Only in 2020"],
         "No — more days near the mean AND more extreme days than the normal curve predicts",
         "SPY returns have 'fat tails': extreme days happen far more often than a normal distribution expects."),
    ]
    score = 0
    for i, (q, opts, ans, why) in enumerate(quiz, 1):
        pick = st.radio(f"**Q{i}. {q}**", opts, index=None, key=f"q{i}")
        if pick is not None:
            if pick == ans:
                score += 1
                st.success(f"✅ Correct! {why}")
            else:
                st.error(f"❌ Not quite. Correct answer: **{ans}**. {why}")
    st.metric("Your score", f"{score} / {len(quiz)}")
