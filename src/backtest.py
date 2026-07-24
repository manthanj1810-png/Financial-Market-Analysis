import numpy as np
import pandas as pd


def generate_sma_crossover_signal(df: pd.DataFrame, fast_col="SMA20", slow_col="SMA50") -> pd.Series:
    
    raw_signal = np.where(df[fast_col] > df[slow_col], 1, 0)
    signal = pd.Series(raw_signal, index=df.index)
    position = signal.shift(1).fillna(0)
    return position


def run_backtest(df: pd.DataFrame, position: pd.Series, transaction_cost: float = 0.001) -> pd.DataFrame:
    
    out = df.copy()
    out["log_return"] = np.log(out["Close"] / out["Close"].shift(1))
    out["position"] = position
    out = out.dropna(subset=["log_return"])

    out["strategy_return"] = out["position"] * out["log_return"]
    out["trade"] = out["position"].diff().abs().fillna(0)
    out["strategy_return_net"] = out["strategy_return"] - (out["trade"] * transaction_cost)

    out["cum_buyhold"] = out["log_return"].cumsum().apply(np.exp)
    out["cum_strategy_gross"] = out["strategy_return"].cumsum().apply(np.exp)
    out["cum_strategy_net"] = out["strategy_return_net"].cumsum().apply(np.exp)

    return out


def compute_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict:
    
    total_return = np.exp(returns.sum()) - 1
    ann_return = returns.mean() * periods_per_year
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    cum = returns.cumsum().apply(np.exp)
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def print_metrics(metrics: dict, label: str = ""):
    """Pretty-print a metrics dict."""
    print(f"\n--- {label} ---")
    print(f"Total return:        {metrics['total_return']*100:8.2f}%")
    print(f"Annualized return:   {metrics['annualized_return']*100:8.2f}%")
    print(f"Annualized vol:      {metrics['annualized_vol']*100:8.2f}%")
    print(f"Sharpe ratio:        {metrics['sharpe']:8.2f}")
    print(f"Max drawdown:        {metrics['max_drawdown']*100:8.2f}%")