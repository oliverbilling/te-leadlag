"""Phase 2: Data pipeline â€” fetch, align, stationarity-test."""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from pathlib import Path

from src.data import build_dataset, SECTOR_NAMES

ROOT    = Path(__file__).parent
FIGDIR  = ROOT / "results" / "figures"
TABDIR  = ROOT / "results" / "tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("PHASE 2: DATA PIPELINE")
print("=" * 65)

ds = build_dataset(verbose=True)

daily   = ds["daily"]
weekly  = ds["weekly"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]

# â”€â”€ Summary table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\nâ”€â”€ Series Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
for col in daily.columns:
    s = daily[col]
    print(f"  {col:8s}  N={len(s):5d}  mean={s.mean():+.5f}  std={s.std():.5f}  "
          f"min={s.min():+.5f}  max={s.max():+.5f}")

# â”€â”€ Stationarity summary table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
stat = ds["stationarity"]
rows = []
for k, v in stat.items():
    rows.append({
        "Series": k,
        "ADF p": f"{v['adf_p']:.4f}",
        "ADF (reject unit root?)": "Yes" if v["adf_reject_unit_root"] else "No",
        "KPSS p": f"{v['kpss_p']:.4f}",
        "KPSS (fail reject stat?)": "Yes" if v["kpss_fail_reject"] else "No",
        "Verdict": "Stationary" if v["stationary"] else ("Mixed" if v["mixed"] else "Non-stat"),
    })
stat_df = pd.DataFrame(rows)
stat_df.to_csv(TABDIR / "stationarity_tests.csv", index=False)
print("\nâ”€â”€ Stationarity test results (saved to results/tables/stationarity_tests.csv) â”€â”€")
print(stat_df.to_string(index=False))

# â”€â”€ Plot 1: Equity log-returns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
for ax, ticker in zip(axes.flat, etickers):
    ax.plot(daily.index, daily[ticker], lw=0.4, color="steelblue")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"{ticker} â€” {SECTOR_NAMES.get(ticker, ticker)}", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
fig.suptitle("Daily Log-Returns â€” Sector ETFs", fontsize=12, fontweight="bold")
fig.autofmt_xdate()
plt.tight_layout()
fig.savefig(FIGDIR / "equity_returns.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Figure saved: results/figures/equity_returns.png")

# â”€â”€ Plot 2: Credit spread levels and changes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
credit_levels = ds["credit_levels"]
# Only plot tickers that have a raw level in FRED data (skip derived series)
plot_ctickers = [ct for ct in ctickers if ct in credit_levels.columns]
fig, axes = plt.subplots(2, len(plot_ctickers), figsize=(12, 5), sharex=True)
if len(plot_ctickers) == 1:
    axes = axes.reshape(2, 1)

for j, ct in enumerate(plot_ctickers):
    lvl = credit_levels[ct].reindex(daily.index, method="ffill")
    chg = daily[ct]
    axes[0, j].plot(daily.index, lvl, lw=0.8, color="firebrick")
    axes[0, j].set_title(f"{ct} Level (%)", fontsize=9)
    axes[1, j].plot(daily.index, chg, lw=0.4, color="darkorange")
    axes[1, j].axhline(0, color="black", lw=0.5)
    axes[1, j].set_title(f"{ct} Daily Change (bps)", fontsize=9)

fig.suptitle("Credit Spread Levels & Daily Changes (FRED)", fontsize=12, fontweight="bold")
fig.autofmt_xdate()
plt.tight_layout()
fig.savefig(FIGDIR / "credit_series.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/credit_series.png")

# â”€â”€ Plot 3: VIX â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if "VIX" in daily.columns:
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(daily.index, daily["VIX"], lw=0.6, color="purple")
    ax.axhline(20, color="gray", lw=0.8, ls="--", label="VIX=20")
    ax.axhline(30, color="red",  lw=0.8, ls="--", label="VIX=30")
    ax.fill_between(daily.index, daily["VIX"], 20,
                    where=daily["VIX"] > 20, alpha=0.15, color="red")
    ax.set_title("VIX (CBOE Volatility Index) â€” daily level", fontsize=10)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(FIGDIR / "vix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: results/figures/vix.png")

print(f"\nâœ“ Phase 2 complete.")
print(f"  Daily dataset: {daily.shape[0]} obs  {daily.index[0].date()} â†’ {daily.index[-1].date()}")
print(f"  Weekly dataset: {weekly.shape[0]} obs")
print(f"  All series targeted for stationarity: âœ“ (see table above)")

