
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt

from src.data_loader import get_price_data
from src.indicators import add_all_indicators
from src.backtest import generate_sma_crossover_signal, run_backtest, compute_metrics, print_metrics

TICKER = "DEMO_STOCK"
TRANSACTION_COST = 0.001  

df = get_price_data(TICKER, start="2021-01-01", end="2026-07-24")
df = add_all_indicators(df).dropna()

position = generate_sma_crossover_signal(df, fast_col="SMA20", slow_col="SMA50")
result = run_backtest(df, position, transaction_cost=TRANSACTION_COST)

print("=" * 60)
print("BACKTEST RESULTS")
print("=" * 60)
m_bh = compute_metrics(result["log_return"])
print_metrics(m_bh, "Buy & Hold")

m_gross = compute_metrics(result["strategy_return"])
print_metrics(m_gross, "SMA Crossover (no transaction costs)")

m_net = compute_metrics(result["strategy_return_net"])
print_metrics(m_net, "SMA Crossover (WITH transaction costs)")

n_trades = int(result["trade"].sum())
print(f"\nNumber of trades (position changes): {n_trades}")
print(f"Time spent in market: {result['position'].mean()*100:.1f}% of days")


fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                          gridspec_kw={"height_ratios": [2.5, 1]})

axes[0].plot(result.index, result["cum_buyhold"], label="Buy & Hold", color="#111827", linewidth=1.3)
axes[0].plot(result.index, result["cum_strategy_gross"], label="SMA Crossover (gross)", color="#2563eb", linewidth=1.3)
axes[0].plot(result.index, result["cum_strategy_net"], label="SMA Crossover (net of costs)", color="#dc2626", linewidth=1.3, linestyle="--")
axes[0].set_title(f"{TICKER} — Strategy vs Buy & Hold (Growth of $1)")
axes[0].set_ylabel("Growth of $1")
axes[0].legend(loc="upper left", fontsize=9)
axes[0].grid(alpha=0.3)

in_market = result["position"] == 1
axes[1].fill_between(result.index, 0, 1, where=in_market, color="#86efac", alpha=0.5, step="mid", label="In market (long)")
axes[1].set_title("Position Over Time")
axes[1].set_yticks([])
axes[1].legend(loc="upper left", fontsize=8)

plt.tight_layout()
os.makedirs("charts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
plt.savefig("charts/backtest.png", dpi=130)
print("\nSaved chart to charts/backtest.png")

result.to_csv("data/processed/backtest.csv")
print("Saved backtest data to data/processed/backtest.csv")