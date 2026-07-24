import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np

from src.indicators import sma, bollinger_bands, rsi, macd, add_all_indicators


def test_sma_matches_manual_average():
    prices = pd.Series([10, 20, 30, 40, 50])
    result = sma(prices, window=2)
    assert result.iloc[1] == 15
    assert result.iloc[4] == 45


def test_sma_first_values_are_nan():
    prices = pd.Series([10, 20, 30, 40, 50])
    result = sma(prices, window=3)
    assert pd.isna(result.iloc[0])
    assert pd.isna(result.iloc[1])
    assert not pd.isna(result.iloc[2])


def test_bollinger_bands_upper_above_lower():
    prices = pd.Series(np.random.default_rng(1).normal(100, 5, 100))
    mid, upper, lower = bollinger_bands(prices, window=20, num_std=2.0)
    valid = mid.notna()
    assert (upper[valid] >= lower[valid]).all()


def test_bollinger_bands_middle_equals_sma():
    prices = pd.Series(np.random.default_rng(1).normal(100, 5, 60))
    mid, _, _ = bollinger_bands(prices, window=20)
    expected_mid = sma(prices, window=20)
    pd.testing.assert_series_equal(mid, expected_mid)


def test_rsi_bounded_between_0_and_100():
    prices = pd.Series(np.random.default_rng(2).normal(100, 5, 100).cumsum())
    result = rsi(prices, window=14).dropna()
    assert (result >= 0).all()
    assert (result <= 100).all()


def test_rsi_is_high_for_strictly_increasing_prices():
    
    prices = pd.Series(range(1, 30))
    result = rsi(prices, window=14).dropna()
    assert (result > 90).all()


def test_macd_histogram_equals_macd_minus_signal():
    prices = pd.Series(np.random.default_rng(3).normal(100, 5, 100).cumsum())
    macd_line, signal_line, hist = macd(prices)
    pd.testing.assert_series_equal(hist, macd_line - signal_line)


def test_add_all_indicators_adds_expected_columns():
    df = pd.DataFrame({
        "Close": np.random.default_rng(4).normal(100, 5, 100).cumsum()
    })
    result = add_all_indicators(df)
    expected_cols = {"SMA20", "SMA50", "BB_mid", "BB_upper", "BB_lower",
                      "RSI14", "MACD", "MACD_signal", "MACD_hist"}
    assert expected_cols.issubset(set(result.columns))