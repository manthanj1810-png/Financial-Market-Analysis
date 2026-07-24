import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import get_price_data
from src.indicators import add_all_indicators

TICKER = "DEMO_STOCK"
df = get_price_data(TICKER, start="2021-01-01", end="2026-07-24")
df = add_all_indicators(df)
df = df.dropna()

print("Sample of computed indicators:")
print(df[["Close", "SMA20", "SMA50", "RSI14", "MACD", "MACD_signal"]].tail(10))


fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True,
                          gridspec_kw={"height_ratios": [2.2, 1, 1]})

axes[0].plot(df.index, df["Close"], label="Close", color="#111827", linewidth=1)
axes[0].plot(df.index, df["SMA20"], label="SMA 20", color="#2563eb", linewidth=1)
axes[0].plot(df.index, df["SMA50"], label="SMA 50", color="#dc2626", linewidth=1)
axes[0].fill_between(df.index, df["BB_lower"], df["BB_upper"], color="#93c5fd", alpha=0.2, label="Bollinger Bands (20,2)")
axes[0].set_title(f"{TICKER} — Price, Moving Averages, Bollinger Bands")
axes[0].legend(loc="upper left", fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(df.index, df["RSI14"], color="#7c3aed", linewidth=1)
axes[1].axhline(70, color="red", linestyle="--", linewidth=0.8, label="Overbought (70)")
axes[1].axhline(30, color="green", linestyle="--", linewidth=0.8, label="Oversold (30)")
axes[1].set_title("RSI (14-day)")
axes[1].set_ylim(0, 100)
axes[1].legend(loc="upper left", fontsize=8)
axes[1].grid(alpha=0.3)

axes[2].plot(df.index, df["MACD"], label="MACD", color="#2563eb", linewidth=1)
axes[2].plot(df.index, df["MACD_signal"], label="Signal", color="#dc2626", linewidth=1)
axes[2].bar(df.index, df["MACD_hist"], color=np.where(df["MACD_hist"] >= 0, "#86efac", "#fca5a5"), width=1.5)
axes[2].set_title("MACD (12, 26, 9)")
axes[2].legend(loc="upper left", fontsize=8)
axes[2].grid(alpha=0.3)

plt.tight_layout()
os.makedirs("charts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
plt.savefig("charts/indicators.png", dpi=130)
print("\nSaved chart to charts/indicators.png")

df.to_csv("data/processed/indicators.csv")
print("Saved processed data to data/processed/indicators.csv")