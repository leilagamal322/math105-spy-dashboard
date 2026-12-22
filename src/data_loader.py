"""Data collection, cleaning and validation for SPY (SPDR S&P 500 ETF Trust).

PRIMARY SOURCE (used for every result in this project)
------------------------------------------------------
State Street Global Advisors (SSGA), the issuer of SPY, publishes two official files:
  1. Daily NAV history:   https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx
  2. All distributions:   https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx
Why not Yahoo Finance? Yahoo Finance (and Stooq, Nasdaq, MarketWatch) refused all
connections from the network the analysis ran on, so the yfinance download failed.
The issuer's own data is an authoritative replacement. `download_yahoo()` is kept
below so the project can be cross-checked with yfinance on a network that allows it.

Adjusted price
--------------
Like Yahoo's "Adj Close", we adjust for dividends: on every ex-dividend date, all
earlier prices are multiplied by (1 - dividend / previous close). Daily returns from
the adjusted series therefore include dividends (total return).

Study window 2015-2025. 2014 is loaded only as a warm-up so the 200-day moving
average exists on the first trading day of 2015; it is never used in any statistic.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

TICKER = "SPY"
WARMUP_START = "2014-01-01"
STUDY_START = "2015-01-01"
STUDY_END = "2025-12-31"
TRAIN_END = "2022-12-31"   # 2015-2022 = training / setup
TEST_START = "2023-01-01"  # 2023-2025 = testing / final comparison

NAV_URL = "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx"
DIST_URL = "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx"
NAV_XLSX = RAW_DIR / "ssga_navhist_spy.xlsx"
DIST_XLSX = RAW_DIR / "ssga_spdr_historical_distributions.xlsx"
RAW_NAV_CSV = RAW_DIR / "spy_nav_raw.csv"
RAW_DIST_CSV = RAW_DIR / "spy_distributions_raw.csv"
PROC_FILE = PROC_DIR / "spy_processed.csv"
LOG_FILE = RAW_DIR / "collection_log.json"
COLLECTED_UTC = "2026-12-22T14:47:58Z"   # when the two SSGA files in data/raw were downloaded


def _fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def download_raw(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get the official SSGA files (download only if missing or force=True) and
    extract SPY's daily NAV and distribution history as plain CSV files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    collected = COLLECTED_UTC
    if force or not NAV_XLSX.exists() or not DIST_XLSX.exists():
        _fetch(NAV_URL, NAV_XLSX)
        _fetch(DIST_URL, DIST_XLSX)
        collected = datetime.now(timezone.utc).isoformat(timespec="seconds")

    raw = pd.read_excel(NAV_XLSX, header=None)
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Date"][0]   # find the header row
    nav = raw.iloc[hdr + 1:].copy()
    nav.columns = [str(c).strip() for c in raw.iloc[hdr]]
    nav = nav[nav["Date"].astype(str).str.match(r"^\d{2}-[A-Za-z]{3}-\d{4}$")].copy()
    nav["Date"] = pd.to_datetime(nav["Date"], format="%d-%b-%Y")
    nav = nav.rename(columns={"Shares Outstanding": "SharesOutstanding", "Total Net Assets": "TotalNetAssets"})
    for c in ["NAV", "SharesOutstanding", "TotalNetAssets"]:
        nav[c] = pd.to_numeric(nav[c], errors="coerce")   # "-" = not reported
    nav = nav.sort_values("Date")[["Date", "NAV", "SharesOutstanding", "TotalNetAssets"]]
    nav.to_csv(RAW_NAV_CSV, index=False)

    dist = pd.read_excel(DIST_XLSX, header=0, dtype=str)
    dist = dist[dist["TICKER"].str.strip() == TICKER].copy()
    dist["ExDate"] = pd.to_datetime(dist["EX-DATE"].str.strip(), format="%m/%d/%Y")
    for c in ["DIVIDEND ($)", "SHORT TERM CAPITAL GAIN ($)", "LONG TERM CAPITAL GAIN ($)"]:
        dist[c] = pd.to_numeric(dist[c].str.strip(), errors="coerce").fillna(0.0)
    dist["Total ($)"] = dist["DIVIDEND ($)"] + dist["SHORT TERM CAPITAL GAIN ($)"] + dist["LONG TERM CAPITAL GAIN ($)"]
    dist = dist.sort_values("ExDate")[["ExDate", "RECORD DATE", "PAYABLE DATE", "DIVIDEND ($)",
                                       "SHORT TERM CAPITAL GAIN ($)", "LONG TERM CAPITAL GAIN ($)", "Total ($)"]]
    dist.to_csv(RAW_DIST_CSV, index=False)

    LOG_FILE.write_text(json.dumps({
        "ticker": TICKER,
        "source": "State Street Global Advisors (SSGA) - official SPY NAV history and SPDR historical distributions",
        "nav_url": NAV_URL, "distributions_url": DIST_URL,
        "collected_utc": collected,
        "nav_rows_total": int(len(nav)),
        "nav_first_date": str(nav["Date"].min().date()), "nav_last_date": str(nav["Date"].max().date()),
        "spy_distributions_total": int(len(dist)),
        "note": "Yahoo Finance was unreachable from the analysis network; see data_loader.py docstring.",
    }, indent=2))
    return nav, dist


def clean(nav: pd.DataFrame, dist: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_raw_all_history": int(len(nav))}
    df = nav[(nav["Date"] >= WARMUP_START) & (nav["Date"] <= STUDY_END)].copy()
    rep["rows_in_2014_2025"] = int(len(df))
    rep["duplicate_dates_removed"] = int(df.duplicated("Date").sum())
    df = df.drop_duplicates("Date")
    rep["rows_with_missing_values_removed"] = int(df["NAV"].isna().sum())
    df = df.dropna(subset=["NAV"])
    rep["rows_with_non_positive_price_removed"] = int((df["NAV"] <= 0).sum())
    df = df[df["NAV"] > 0].reset_index(drop=True)
    rep["weekend_dates_found"] = int((df["Date"].dt.day_of_week >= 5).sum())

    # --- dividend adjustment (same idea as Yahoo's Adj Close) ---
    df["Close"] = df["NAV"]
    df["Dividend"] = 0.0
    d = dist[(dist["ExDate"] > df["Date"].min()) & (dist["ExDate"] <= df["Date"].max())]
    unmatched = 0
    for ex, amt in zip(d["ExDate"], d["Total ($)"]):
        pos = df.index[df["Date"] >= ex]
        if len(pos) == 0:
            continue
        if df.loc[pos[0], "Date"] != ex:
            unmatched += 1
        df.loc[pos[0], "Dividend"] += amt
    rep["distributions_applied_2014_2025"] = int((df["Dividend"] > 0).sum())
    rep["distributions_not_on_a_trading_day"] = unmatched
    prev_close = df["Close"].shift(1)
    step = np.where(df["Dividend"] > 0, 1 - df["Dividend"] / prev_close, 1.0)
    # factor for day t = product of steps for all ex-dates AFTER t
    factor = pd.Series(step[::-1]).cumprod()[::-1].shift(-1).fillna(1.0).to_numpy()
    df["Adj Close"] = df["Close"] * factor

    df["Return"] = df["Adj Close"].pct_change() * 100           # % daily return
    df["PriceOnlyReturn"] = df["Close"].pct_change() * 100      # without dividends (for comparison)
    df["MA50"] = df["Adj Close"].rolling(50).mean()
    df["MA200"] = df["Adj Close"].rolling(200).mean()
    df["Period"] = np.where(df["Date"] < STUDY_START, "warm-up",
                    np.where(df["Date"] <= TRAIN_END, "training", "testing"))

    study = df[df["Period"] != "warm-up"]
    yearly = study.groupby(study["Date"].dt.year).size()
    rep.update({
        "study_trading_days": int(len(study)),
        "study_first_date": str(study["Date"].min().date()),
        "study_last_date": str(study["Date"].max().date()),
        "training_days": int((df["Period"] == "training").sum()),
        "testing_days": int((df["Period"] == "testing").sum()),
        "trading_days_per_year": {int(k): int(v) for k, v in yearly.items()},
        "dividends_in_study_window_$": float(study["Dividend"].sum()),
        "largest_abs_daily_return_pct": float(study["Return"].abs().max()),
        "largest_abs_return_date": str(study.loc[study["Return"].abs().idxmax(), "Date"].date()),
        "nav_first_study_day": float(study["Close"].iloc[0]), "nav_last_study_day": float(study["Close"].iloc[-1]),
    })
    cols = ["Date", "Close", "Dividend", "Adj Close", "SharesOutstanding", "TotalNetAssets",
            "Return", "PriceOnlyReturn", "MA50", "MA200", "Period"]
    return df[cols], rep


def load_data(force_download: bool = False, rebuild: bool = False) -> pd.DataFrame:
    if PROC_FILE.exists() and not (force_download or rebuild):
        return pd.read_csv(PROC_FILE, parse_dates=["Date"])
    nav, dist = download_raw(force=force_download)
    df, rep = clean(nav, dist)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROC_FILE, index=False)
    (PROC_DIR / "cleaning_report.json").write_text(json.dumps(rep, indent=2))
    return df


def study_returns(df: pd.DataFrame, period: str | None = None) -> pd.Series:
    d = df[df["Period"] != "warm-up"]
    if period:
        d = d[d["Period"] == period]
    return d.set_index("Date")["Return"].dropna()


def download_yahoo(start: str = WARMUP_START, end: str = "2026-01-01") -> pd.DataFrame:
    """Optional cross-check with Yahoo Finance (needs a network that can reach Yahoo).
    Returns Date, Open, High, Low, Close, Adj Close, Volume."""
    import yfinance as yf
    df = yf.download(TICKER, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.reset_index()[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]


if __name__ == "__main__":
    load_data(rebuild=True)
    print((PROC_DIR / "cleaning_report.json").read_text())
