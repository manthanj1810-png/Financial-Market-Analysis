
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import get_price_data, get_simulated_macro_rate
from src.correlation import compute_returns, correlation_matrix, rolling_correlation, macro_correlation

TICKERS = ["TECH_CO", "BANK_CO", "ENERGY_CO"]
START, END = "2021-01-01", "2026-07-24"

prices = {t: get_price_data(t, start=START, end=END)["Close"] for t in TICKERS}
price_df = __import__("pandas").DataFrame(prices)
returns_df = compute_returns(price_df)

corr_matrix = correlation_matrix(returns_df)
print("=" * 60)
print("Full-period correlation matrix (daily log returns)")
print("=" * 60)
print(corr_matrix.round(3))

pair = (TICKERS[0], TICKERS[1])
roll_corr = rolling_correlation(returns_df, pair[0], pair[1], window=60)

macro_df = get_simulated_macro_rate(START, END)
macro_corr = macro_correlation(price_df, macro_df["policy_rate"], horizon=60)
print("\n" + "=" * 60)
print("Correlation: 60-day stock returns vs interest rate LEVEL")
print("=" * 60)
print(macro_corr.round(3))
print("\n(Caveat: correlation of two trending series can be spurious - see docs/methodology.md)")


fig, axes = plt.subplots(3, 1, figsize=(11, 12))

im = axes[0].imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].set_xticks(range(len(TICKERS)))
axes[0].set_yticks(range(len(TICKERS)))
axes[0].set_xticklabels(TICKERS)
axes[0].set_yticklabels(TICKERS)
for i in range(len(TICKERS)):
    for j in range(len(TICKERS)):
        axes[0].text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center",
                     color="white" if abs(corr_matrix.iloc[i, j]) > 0.5 else "black")
axes[0].set_title("Full-Period Correlation Matrix (Daily Returns)")
plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

axes[1].plot(roll_corr.index, roll_corr, color="#7c3aed", linewidth=1)
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].set_title(f"Rolling 60-Day Correlation: {pair[0]} vs {pair[1]}")
axes[1].set_ylim(-1, 1)
axes[1].grid(alpha=0.3)

ax2 = axes[2]
ax2b = ax2.twinx()
ax2.plot(price_df.index, price_df[TICKERS[1]], color="#2563eb", label=TICKERS[1])
ax2b.plot(macro_df.index, macro_df["policy_rate"], color="#dc2626", label="Simulated policy rate (%)")
ax2.set_ylabel(f"{TICKERS[1]} price", color="#2563eb")
ax2b.set_ylabel("Policy rate (%)", color="#dc2626")
ax2.set_title(f"{TICKERS[1]} Price vs Simulated Macro Rate")
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

plt.tight_layout()
os.makedirs("charts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
plt.savefig("charts/correlation_macro.png", dpi=130)
print("\nSaved chart to charts/correlation_macro.png")

returns_df.to_csv("data/processed/returns.csv")
macro_df.to_csv("data/processed/macro.csv")
print("Saved data files")