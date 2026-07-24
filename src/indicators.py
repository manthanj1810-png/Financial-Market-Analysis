
import pandas as pd
import numpy as np


def sma(close: pd.Series, window: int) -> pd.Series:
   
    return close.rolling(window=window).mean()


def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0):
    
    middle = sma(close, window)
    rolling_std = close.rolling(window=window).std()
    upper = middle + num_std * rolling_std
    lower = middle - num_std * rolling_std
    return middle, upper, lower


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    
    out = df.copy()
    out["SMA20"] = sma(out["Close"], 20)
    out["SMA50"] = sma(out["Close"], 50)
    out["BB_mid"], out["BB_upper"], out["BB_lower"] = bollinger_bands(out["Close"], 20, 2.0)
    out["RSI14"] = rsi(out["Close"], 14)
    out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd(out["Close"])
    return out