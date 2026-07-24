import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np

from src.backtest import generate_sma_crossover_signal, run_backtest, compute_metrics


def _sample_df():
    dates = pd.date_range("2022-01-01", periods=10, freq="B")
    close = pd.Series([100, 101, 99, 102, 105, 108, 107, 110, 112, 115], index=dates)
    fast = pd.Series([100, 100, 100, 101, 103, 106, 107, 108, 110, 112], index=dates)  # SMA20 stand-in
    slow = pd.Series([100, 101, 101, 101, 101, 102, 104, 105, 106, 108], index=dates)  # SMA50 stand-in
    return pd.DataFrame({"Close": close, "SMA20": fast, "SMA50": slow})


def test_signal_is_shifted_forward_no_lookahead():
    df = _sample_df()
    position = generate_sma_crossover_signal(df)
    
    assert position.iloc[0] == 0
    
    raw_signal = (df["SMA20"] > df["SMA50"]).astype(int)
    for t in range(1, len(df)):
        assert position.iloc[t] == raw_signal.iloc[t - 1]


def test_backtest_output_has_expected_columns():
    df = _sample_df()
    position = generate_sma_crossover_signal(df)
    result = run_backtest(df, position, transaction_cost=0.001)
    expected_cols = {"log_return", "position", "strategy_return", "trade",
                      "strategy_return_net", "cum_buyhold", "cum_strategy_gross", "cum_strategy_net"}
    assert expected_cols.issubset(set(result.columns))


def test_transaction_costs_reduce_net_return_when_trades_occur():
    df = _sample_df()
    position = generate_sma_crossover_signal(df)
    result = run_backtest(df, position, transaction_cost=0.01)  # large cost to make effect obvious
    if result["trade"].sum() > 0:
        assert result["strategy_return_net"].sum() < result["strategy_return"].sum()


def test_zero_position_gives_zero_strategy_return():
    df = _sample_df()
    flat_position = pd.Series(0, index=df.index)
    result = run_backtest(df, flat_position)
    assert (result["strategy_return"] == 0).all()


def test_full_position_matches_buy_and_hold():
    df = _sample_df()
    full_position = pd.Series(1, index=df.index)
    result = run_backtest(df, full_position, transaction_cost=0.0)
    pd.testing.assert_series_equal(
        result["strategy_return"], result["log_return"], check_names=False
    )


def test_compute_metrics_returns_expected_keys():
    returns = pd.Series(np.random.default_rng(5).normal(0.0005, 0.01, 252))
    metrics = compute_metrics(returns)
    expected_keys = {"total_return", "annualized_return", "annualized_vol", "sharpe", "max_drawdown"}
    assert expected_keys.issubset(set(metrics.keys()))


def test_max_drawdown_is_never_positive():
    returns = pd.Series(np.random.default_rng(6).normal(0.0002, 0.02, 500))
    metrics = compute_metrics(returns)
    assert metrics["max_drawdown"] <= 0