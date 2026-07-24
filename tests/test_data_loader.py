import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import get_price_data, get_simulated_macro_rate


def test_returns_expected_columns():
    df = get_price_data("TEST_TICKER", start="2022-01-01", end="2022-06-01")
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_no_missing_values():
    df = get_price_data("TEST_TICKER", start="2022-01-01", end="2022-06-01")
    assert df.isnull().sum().sum() == 0


def test_prices_are_positive():
    df = get_price_data("TEST_TICKER", start="2022-01-01", end="2022-06-01")
    assert (df["Close"] > 0).all()
    assert (df["Low"] > 0).all()


def test_high_is_always_gte_low():
    df = get_price_data("TEST_TICKER", start="2022-01-01", end="2022-06-01")
    assert (df["High"] >= df["Low"]).all()


def test_same_ticker_same_seed_is_reproducible():
    df1 = get_price_data("REPEAT_TICKER", start="2022-01-01", end="2022-03-01")
    df2 = get_price_data("REPEAT_TICKER", start="2022-01-01", end="2022-03-01")
    assert (df1["Close"] == df2["Close"]).all()


def test_different_tickers_are_not_identical():
    df1 = get_price_data("TICKER_A", start="2022-01-01", end="2022-06-01")
    df2 = get_price_data("TICKER_B", start="2022-01-01", end="2022-06-01")
    assert not (df1["Close"] == df2["Close"]).all()


def test_macro_rate_within_reasonable_bounds():
    macro_df = get_simulated_macro_rate("2022-01-01", "2022-12-31")
    assert (macro_df["policy_rate"] >= 0.25).all()
    assert (macro_df["policy_rate"] <= 8.0).all()