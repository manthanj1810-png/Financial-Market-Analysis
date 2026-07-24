import pandas as pd
import numpy as np
import hashlib
 
 
def _stable_hash(text: str) -> int:
    """
    A deterministic string hash, unlike Python's built-in hash() which is
    randomized per-process (for security/DoS-resistance reasons) and
    therefore gives DIFFERENT results across separate runs of the same
    script. Using hashlib here ensures the same ticker always maps to the
    same seed/beta/base_price, run after run - required for this project's
    reproducibility claims and for test_same_ticker_same_seed_is_reproducible
    to actually mean something across process restarts, not just within one.
    """
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)
 
_MARKET_FACTOR_CACHE = {}
 
 
def _get_market_factor(start, end):
    """
    A shared 'market-wide' daily return series that all synthetic stocks
    partially load onto (like a market index e.g. Nifty/S&P500 in real
    life). This is what makes individual synthetic stocks correlated with
    each other, the way real stocks are (this is what 'beta' measures in
    finance, i.e. CAPM).
    """
    key = (start, end)
    if key in _MARKET_FACTOR_CACHE:
        return _MARKET_FACTOR_CACHE[key]
 
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    mrng = np.random.default_rng(12345)  # fixed seed -> same market for every ticker
    omega, alpha, beta = 1e-6, 0.08, 0.88
    var = np.zeros(n)
    var[0] = omega / (1 - alpha - beta)
    shocks = mrng.standard_normal(n)
    market_returns = np.zeros(n)
    drift = 0.00025
    for t in range(1, n):
        var[t] = min(omega + alpha * (market_returns[t - 1] ** 2) + beta * var[t - 1], 0.02)
        market_returns[t] = drift + np.sqrt(var[t]) * shocks[t]
 
    series = pd.Series(market_returns, index=dates)
    _MARKET_FACTOR_CACHE[key] = series
    return series
 
 
def get_price_data(ticker, start="2021-01-01", end="2026-07-24", use_real_data=False):
    """
    Fetch daily OHLCV price data for a ticker.
 
    Parameters
    ----------
    ticker : str
        Stock symbol, e.g. "AAPL", "RELIANCE.NS"
    start, end : str
        Date range in 'YYYY-MM-DD' format
    use_real_data : bool
        If True, tries yfinance (needs internet). If False, generates
        synthetic data with the same statistical shape.
 
    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume, indexed by Date
    """
    if use_real_data:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
 
    return _generate_synthetic_prices(ticker, start, end)
 
 
def _generate_synthetic_prices(ticker, start, end, seed=None):
    """Generates realistic daily OHLCV price data for one ticker."""
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    rng = np.random.default_rng(seed if seed is not None else (_stable_hash(ticker)) % (2**32))
 
    omega, alpha, beta = 1e-6, 0.08, 0.88
    var = np.zeros(n)
    var[0] = omega / (1 - alpha - beta)
 
    t_dof = 5
    raw_shocks = rng.standard_t(df=t_dof, size=n)
    shocks = raw_shocks / np.sqrt(t_dof / (t_dof - 2))  # rescale to unit variance
    shocks = np.clip(shocks, -6, 6)
 
    idio_returns = np.zeros(n)
    drift = 0.0003
 
    for t in range(1, n):
        var[t] = omega + alpha * (idio_returns[t - 1] ** 2) + beta * var[t - 1]
        var[t] = min(var[t], 0.02)
        idio_returns[t] = drift + np.sqrt(var[t]) * shocks[t]
 
    # Blend in shared market factor so tickers correlate realistically
    market = _get_market_factor(start, end).values
    stock_beta = 0.5 + ((_stable_hash(ticker)) % 100) / 100.0  # beta in [0.5, 1.5]
    daily_returns = stock_beta * market + idio_returns
 
    base_price = 100 + ((_stable_hash(ticker)) % 400)
    price_path = base_price * np.exp(np.cumsum(daily_returns))
 
    close = price_path
    intraday_range = close * rng.uniform(0.005, 0.02, size=n)
    high = close + intraday_range * rng.uniform(0.3, 1.0, size=n)
    low = close - intraday_range * rng.uniform(0.3, 1.0, size=n)
    open_ = low + (high - low) * rng.uniform(0, 1, size=n)
    volume = rng.integers(1_000_000, 8_000_000, size=n)
 
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df
 
 
def get_simulated_macro_rate(start, end, seed=42):
    """
    A simulated policy interest rate series with regime shifts (hiking /
    cutting cycles), standing in for something like the Fed Funds rate or
    10-year Treasury yield. Real analysis should pull this from FRED
    (fredapi / pandas_datareader) instead.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
 
    rate_changes = rng.normal(0, 0.01, n)
    regime_points = sorted(rng.choice(range(100, n - 100), size=4, replace=False))
    regime_drift = np.zeros(n)
    drift_val = 0.003
    for point in regime_points:
        regime_drift[point:] = drift_val
        drift_val *= -1
 
    rate = 2.0 + np.cumsum(rate_changes + regime_drift)
    rate = np.clip(rate, 0.25, 8.0)
    return pd.DataFrame({"policy_rate": rate}, index=dates)
 
 
if __name__ == "__main__":
    df = get_price_data("DEMO_STOCK")
    print(df.head())
    print(f"\nShape: {df.shape}")