import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from src.data_loader import get_price_data

TICKER = "DEMO_STOCK"
df = get_price_data(TICKER, start="2021-01-01", end="2026-07-24")

print("=" * 60)
print("STAGE 1: Raw price data")
print("=" * 60)
print(df[["Close"]].describe())

df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
df = df.dropna()

print("\n" + "=" * 60)
print("STAGE 2: Returns statistics")
print("=" * 60)
mean_daily_return = df["log_return"].mean()
std_daily_return = df["log_return"].std()

print(f"Mean daily log return:   {mean_daily_return:.5f}  ({mean_daily_return*100:.3f}%)")
print(f"Daily volatility (std):  {std_daily_return:.5f}  ({std_daily_return*100:.3f}%)")

annualized_return = mean_daily_return * 252
annualized_vol = std_daily_return * np.sqrt(252)
print(f"\nAnnualized return (approx):    {annualized_return*100:.2f}%")
print(f"Annualized volatility (approx): {annualized_vol*100:.2f}%")

skew = df["log_return"].skew()
kurt = df["log_return"].kurt()
print(f"\nSkewness: {skew:.3f}")
print(f"Excess kurtosis: {kurt:.3f}  (0 = normal distribution; positive = fat tails)")

fig, axes = plt.subplots(3, 1, figsize=(11, 10))

axes[0].plot(df.index, df["Close"], color="#2563eb", linewidth=1)
axes[0].set_title(f"{TICKER} — Price Trend")
axes[0].set_ylabel("Price ($)")
axes[0].grid(alpha=0.3)

axes[1].plot(df.index, df["log_return"], color="#dc2626", linewidth=0.5)
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].set_title(f"{TICKER} — Daily Log Returns (volatility clustering)")
axes[1].set_ylabel("Log Return")
axes[1].grid(alpha=0.3)

axes[2].hist(df["log_return"], bins=80, color="#7c3aed", alpha=0.7, density=True, label="Actual returns")
x = np.linspace(df["log_return"].min(), df["log_return"].max(), 200)
axes[2].plot(x, norm.pdf(x, mean_daily_return, std_daily_return), color="black",
             linewidth=2, label="Normal distribution\n(same mean/std)")
axes[2].set_title("Return Distribution vs Normal Curve")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
os.makedirs("charts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
plt.savefig("charts/price_returns.png", dpi=130)
print("\nSaved chart to charts/price_returns.png")

df.to_csv("data/processed/price_returns.csv")
print("Saved processed data to data/processed/price_returns.csv")