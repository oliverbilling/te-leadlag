"""Phase 8: Regime analysis â€” net TE flow split by VIX terciles."""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

from src.data import build_dataset, SECTOR_NAMES

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"
CACHE  = ROOT / "data" / "processed"

print("=" * 65)
print("PHASE 8: REGIME ANALYSIS (VIX terciles)")
print("=" * 65)

# â”€â”€ Load â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ds = build_dataset(verbose=False)
daily    = ds["daily"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]
primary_credit = ctickers[0]

# â”€â”€ Load rolling TE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[1] Loading rolling TE results â€¦")
rolling_results = {}
for ticker in etickers:
    cache_f = CACHE / f"rolling_te_{ticker}_{primary_credit}.pkl"
    if cache_f.exists():
        rolling_results[ticker] = pickle.load(open(cache_f, "rb"))
    else:
        print(f"  âš  Rolling TE for {ticker} not found â€” run phase5_rolling_te.py first.")

if not rolling_results:
    print("ERROR: No rolling TE results found. Run phase5_rolling_te.py first.")
    sys.exit(1)

# â”€â”€ Build common net TE DataFrame â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
net_df = {}
for ticker, rte in rolling_results.items():
    idx = pd.DatetimeIndex(rte["dates"])
    net_df[ticker] = pd.Series(rte["net_flow"], index=idx)
net_df = pd.DataFrame(net_df)

# Forward-fill onto daily index
daily_net = net_df.reindex(daily.index, method="ffill")

# â”€â”€ VIX tercile assignment â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[2] Assigning VIX tercile regimes â€¦")
vix = daily["VIX"]
vix_33 = vix.quantile(0.333)
vix_67 = vix.quantile(0.667)

def vix_regime(v):
    if v <= vix_33: return "Low"
    elif v <= vix_67: return "Mid"
    else: return "High"

regime = vix.apply(vix_regime)
print(f"  VIX tercile thresholds: Lowâ‰¤{vix_33:.1f}  Midâ‰¤{vix_67:.1f}  High>{vix_67:.1f}")
print(f"  Regime counts: {regime.value_counts().to_dict()}")

# â”€â”€ Regime statistics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\nâ”€â”€ Net TE Flow by VIX Regime â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
print(f"  {'Ticker':8s}  {'Low-VIX mean':>13s}  {'Mid-VIX mean':>13s}  {'High-VIX mean':>14s}  {'t-stat (H vs L)':>16s}  {'p-value':>8s}  Note")
print("-" * 100)

regime_rows = []
for ticker in etickers:
    if ticker not in daily_net.columns:
        continue
    net = daily_net[ticker].dropna()

    low  = net[regime.reindex(net.index) == "Low"].dropna()
    mid  = net[regime.reindex(net.index) == "Mid"].dropna()
    high = net[regime.reindex(net.index) == "High"].dropna()

    t_stat, p_val = stats.ttest_ind(high, low, equal_var=False)

    # Honest interpretation
    if p_val < 0.05:
        note = ("Credit leads MORE in stress" if high.mean() > low.mean()
                else "Credit leads LESS in stress (both crash together?)")
    else:
        note = "No significant regime effect"

    print(f"  {ticker:8s}  {low.mean():+13.5f}  {mid.mean():+13.5f}  {high.mean():+14.5f}  "
          f"{t_stat:+16.3f}  {p_val:8.4f}  {note}")

    regime_rows.append({
        "Ticker": ticker, "Sector": SECTOR_NAMES.get(ticker, ""),
        "Low-VIX mean": low.mean(), "Mid-VIX mean": mid.mean(),
        "High-VIX mean": high.mean(),
        "t-stat (H vs L)": t_stat, "p-value": p_val,
        "n_Low": len(low), "n_Mid": len(mid), "n_High": len(high),
        "Note": note,
    })

regime_df = pd.DataFrame(regime_rows)
regime_df.to_csv(TABDIR / "regime_analysis.csv", index=False)
print(f"\n  Results saved: results/tables/regime_analysis.csv")

# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flat
COLORS = {"Low": "steelblue", "Mid": "goldenrod", "High": "firebrick"}

for ax, ticker in zip(axes, etickers):
    if ticker not in daily_net.columns:
        ax.set_visible(False)
        continue
    net = daily_net[ticker].dropna()

    regime_means = {}
    regime_sems  = {}
    for reg in ["Low", "Mid", "High"]:
        vals = net[regime.reindex(net.index) == reg].dropna()
        regime_means[reg] = vals.mean()
        regime_sems[reg]  = vals.sem()

    # Box plots
    bp_data = [net[regime.reindex(net.index) == reg].dropna().values
               for reg in ["Low", "Mid", "High"]]
    bp = ax.boxplot(bp_data, tick_labels=["Low VIX", "Mid VIX", "High VIX"],
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=2))
    for patch, color in zip(bp["boxes"], COLORS.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(0, color="black", lw=0.8, ls="--")
    row = regime_df[regime_df["Ticker"] == ticker]
    if len(row):
        p = row.iloc[0]["p-value"]
        t = row.iloc[0]["t-stat (H vs L)"]
        note = row.iloc[0]["Note"]
        ax.set_title(f"{ticker} â€” {SECTOR_NAMES.get(ticker,'')}\n"
                     f"t={t:.2f}  p={p:.3f}  {'*' if p < 0.05 else ''}", fontsize=8)
        ax.text(0.5, 0.02, note, transform=ax.transAxes,
                ha="center", fontsize=6.5, color="gray", style="italic")
    ax.set_ylabel("Net TE (creditâ†’equity) [nats]", fontsize=7)
    ax.grid(True, alpha=0.3, axis="y")

fig.suptitle("Net TE Flow by VIX Regime\n(positive = credit leads equity)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(FIGDIR / "regime_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/regime_analysis.png")

print("\nâœ“ Phase 8 complete.")

