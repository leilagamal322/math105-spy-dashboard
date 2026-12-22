# The $10,000 Investment Challenge — Math 105 dashboard

Interactive dashboard for the Math 105 (Statistics & Probability) project **"Can Mathematics Beat the Stock Market?"**

Two investors start with $10,000 in SPY (S&P 500 ETF):
* **Investor A** buys and holds.
* **Investor B** holds SPY only while the 50-day moving average is above the 200-day average, otherwise cash (0.10% cost per trade, signal applied the next day).

Tabs: the investment challenge (any amount, any period, Monte Carlo probability of losing money), three historical market periods, and a short probability quiz.

**Data:** official SPY daily NAV and distributions from State Street Global Advisors, 2015–2025, adjusted for dividends
(`data/processed/spy_processed.csv`). Sources:
https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx and
https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx

Run locally:
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```
Historical results only — not investment advice.
