"""Investor A (buy and hold) vs. Investor B (50/200-day moving-average rule).

No look-ahead bias
------------------
* MA50 and MA200 on day t use closing prices up to and including day t.
* The signal is known only after the close of day t, so it decides the position
  for the NEXT day:  position[t] = signal[t-1].
* Moving averages are computed on the whole history first, so the first test day
  uses the averages from the last training days (past data only).

Transaction cost
----------------
0.10% of the portfolio value every time Investor B switches between SPY and cash
(and once when either investor first buys). This is a simple allowance for
brokerage fees and the bid-ask spread. Cash earns 0% (a conservative simplification).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COST = 0.001          # 0.10 % per trade
INITIAL = 10_000.0
TRADING_DAYS = 252


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Signal"] = (d["MA50"] > d["MA200"]).astype(int)      # 1 = hold SPY, 0 = cash
    d.loc[d["MA200"].isna(), "Signal"] = 0
    d["Position"] = d["Signal"].shift(1).fillna(0).astype(int)  # act on NEXT day
    return d


def backtest(df: pd.DataFrame, start: str, end: str, initial: float = INITIAL,
             cost: float = COST) -> pd.DataFrame:
    """Daily values of both investors over [start, end]. Both start in cash with
    `initial` dollars at the close of the last trading day before `start`."""
    d = add_signals(df)
    d = d[(d["Date"] >= start) & (d["Date"] <= end)].reset_index(drop=True)
    r = d["Return"] / 100

    # Investor A: buys on day 1 (pays one cost), then holds.
    a_factor = 1 + r
    a_factor.iloc[0] *= (1 - cost)

    # Investor B: in SPY when Position = 1, otherwise cash (0%).
    pos = d["Position"]
    trades = pos.diff().abs()
    trades.iloc[0] = pos.iloc[0]            # starting in SPY counts as a buy
    b_factor = (1 - cost * trades) * (1 + pos * r)

    out = pd.DataFrame({
        "Date": d["Date"], "AdjClose": d["Adj Close"], "MA50": d["MA50"], "MA200": d["MA200"],
        "Signal": d["Signal"], "Position": pos, "Trade": trades.astype(int),
        "SPY_Return_%": d["Return"],
        "A_Return_%": (a_factor - 1) * 100, "B_Return_%": (b_factor - 1) * 100,
    })
    out["A_Value"] = initial * a_factor.cumprod()
    out["B_Value"] = initial * b_factor.cumprod()
    return out


def max_drawdown(values: pd.Series, initial: float | None = None) -> float:
    v = values if initial is None else pd.concat([pd.Series([initial]), values], ignore_index=True)
    return float((v / v.cummax() - 1).min() * 100)


def summarize(bt: pd.DataFrame, initial: float = INITIAL) -> pd.DataFrame:
    rows = {}
    for who, col in [("Investor A (Buy & Hold)", "A"), ("Investor B (Moving Average)", "B")]:
        ret = bt[f"{col}_Return_%"]
        val = bt[f"{col}_Value"]
        invested = int(len(bt)) if col == "A" else int(bt["Position"].sum())
        buys = 1 if col == "A" else int(((bt["Trade"] == 1) & (bt["Position"] == 1)).sum())
        sells = 0 if col == "A" else int(((bt["Trade"] == 1) & (bt["Position"] == 0)).sum())
        daily_std = ret.std(ddof=1)
        rows[who] = {
            "Start value ($)": initial,
            "Final value ($)": float(val.iloc[-1]),
            "Profit ($)": float(val.iloc[-1] - initial),
            "Total return (%)": float((val.iloc[-1] / initial - 1) * 100),
            "Mean daily return (%)": float(ret.mean()),
            "Daily std dev (%)": float(daily_std),
            "Annualized std dev (%)": float(daily_std * np.sqrt(TRADING_DAYS)),
            "Max drawdown (%)": max_drawdown(val, initial),
            "Sharpe ratio (rf = 0)": float(ret.mean() / daily_std * np.sqrt(TRADING_DAYS)),
            "Trading days": int(len(bt)),
            "Days invested": invested,
            "Days in cash": int(len(bt)) - invested,
            "Buy trades": buys,
            "Sell trades": sells,
            "Transaction costs paid ($, approx.)": None,
        }
    s = pd.DataFrame(rows)
    # Approximate dollars paid in costs: cost x portfolio value on each trade day
    for who, col, tcol in [("Investor A (Buy & Hold)", "A", None), ("Investor B (Moving Average)", "B", "Trade")]:
        prev = bt[f"{col}_Value"].shift(1).fillna(initial)
        mask = (bt.index == 0) if tcol is None else (bt[tcol] == 1)
        s.loc["Transaction costs paid ($, approx.)", who] = float((prev[mask] * COST).sum())
    return s


def signal_events(bt: pd.DataFrame) -> pd.DataFrame:
    """Crossover events inside the period (golden cross = buy, death cross = sell)."""
    prev_date = bt["Date"].shift(1)
    ev = bt[bt["Trade"] == 1][["Date", "Position", "AdjClose", "MA50", "MA200"]].copy()
    ev.insert(0, "Crossover seen at close of", prev_date[ev.index].dt.strftime("%Y-%m-%d").fillna("before period"))
    ev = ev.rename(columns={"Date": "First day in new position"})
    ev["Action"] = np.where(ev["Position"] == 1, "BUY (enter SPY)", "SELL (move to cash)")
    return ev.drop(columns="Position").reset_index(drop=True)


def cash_spells(bt: pd.DataFrame) -> pd.DataFrame:
    """Each stretch Investor B spent in cash, and what SPY did meanwhile."""
    grp = (bt["Position"] != bt["Position"].shift()).cumsum()
    rows = []
    for _, g in bt[bt["Position"] == 0].groupby(grp[bt["Position"] == 0]):
        rows.append({"From": g["Date"].iloc[0].date(), "To": g["Date"].iloc[-1].date(), "Days": len(g),
                     "SPY return missed (%)": float(((1 + g["SPY_Return_%"] / 100).prod() - 1) * 100)})
    return pd.DataFrame(rows)


PERIODS = {"2015-2019": ("2015-01-01", "2019-12-31"),
           "2020-2022": ("2020-01-01", "2022-12-31"),
           "2023-2025": ("2023-01-01", "2025-12-31")}


def period_comparison(df: pd.DataFrame, initial: float = INITIAL) -> pd.DataFrame:
    rows = []
    for name, (s, e) in PERIODS.items():
        sm = summarize(backtest(df, s, e, initial), initial)
        for who in sm.columns:
            rows.append({"Period": name, "Investor": who,
                         "Final value ($)": sm.loc["Final value ($)", who],
                         "Total return (%)": sm.loc["Total return (%)", who],
                         "Annualized std dev (%)": sm.loc["Annualized std dev (%)", who],
                         "Max drawdown (%)": sm.loc["Max drawdown (%)", who],
                         "Sharpe ratio (rf = 0)": sm.loc["Sharpe ratio (rf = 0)", who],
                         "Days in cash": sm.loc["Days in cash", who],
                         "Trades": sm.loc["Buy trades", who] + sm.loc["Sell trades", who]})
    return pd.DataFrame(rows)
