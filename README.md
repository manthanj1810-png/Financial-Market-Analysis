# Financial Market Analysis

Price trends, volatility, technical indicators, a backtested trading strategy, and cross-asset correlation — plus a section on where the analysis could go wrong, because that's usually the part people skip.

Data is synthetically generated (see below for why) but statistically realistic: volatility clustering, fat tails, correlated assets. Swap in real data with one flag once you're running this locally.

## Structure

```
src/            reusable functions — data loading, indicators, backtest engine, correlation
scripts/        run these to reproduce each part of the analysis
notebooks/      the whole thing in one notebook, outputs included
tests/          22 pytest tests
data/           generated CSVs (gitignored)
charts/         saved plots
reports/        the write-up, including limitations
docs/           notes on the synthetic data model and the look-ahead bias fix
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 scripts/run_price_analysis.py
python3 scripts/run_indicators.py
python3 scripts/run_backtest.py
python3 scripts/run_correlation_macro.py
```

Or just open `notebooks/full_analysis.ipynb`.

Tests: `pytest tests/ -v`

## Why synthetic data

This was built without internet access to Yahoo Finance, so `src/data_loader.py` generates data that mimics real market behavior instead (GARCH volatility, fat-tailed returns, a shared market factor so different tickers actually correlate). It's seeded deterministically, so numbers reproduce exactly on any machine.

To use real data:

```python
get_price_data("AAPL", start="2021-01-01", end="2026-07-24", use_real_data=True)
```

Same function signature, same downstream code — it just pulls from `yfinance` instead.

## What this covers

- Log vs simple returns, and why raw price isn't the right thing to run statistics on
- Volatility clustering and fat tails vs. a normal distribution
- A look-ahead-bias-safe backtest (signal shifted forward a day — there's a test that checks this directly, not just a comment claiming it)
- Transaction costs modeled explicitly
- Rolling correlation, since correlation between assets isn't fixed over time
- The honest limitations: overfitting, survivorship bias, spurious correlation, single-period backtests not being statistically meaningful