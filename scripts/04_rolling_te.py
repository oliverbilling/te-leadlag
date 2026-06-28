"""
Phase 7: Rolling Transfer Entropy â€” time-varying information flow
across the full sample for all sectors.
"""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from src.data import build_dataset, SECTOR_NAMES
from src.estimators import rolling_te_pair

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"
CACHE  = ROOT / "data" / "processed"

print("=" * 65)
print("PHASE 7: ROLLING TRANSFER ENTROPY")
print("=" * 65)

# Major stress periods (annotated on charts)
STRESS_PERIODS = [
    ("2008-01-01", "2009-06-30",  "GFC 2008",       "firebrick",    0.10),
    ("2011-06-01", "2012-06-30",  "EU Debt 2011",    "darkorange",   0.10),
    ("2015-07-01", "2016-03-31",  "China/Oil 2015",  "goldenrod",    0.10),
    ("2020-02-01", "2020-06-30",  "COVID 2020",      "purple",       0.10),
    ("2022-01-01", "2022-12-31",  "Rate Hikes 2022", "navy",         0.10),
    ("2023-03-01", "2023-05-31",  "Banking stress",  "teal",         0.05),
]

def shade_stress(ax, y_min, y_max):
    for s, e, label, color, alpha in STRESS_PERIODS:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                   color=color, alpha=alpha, zorder=0)

# â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[1] Loading dataset â€¦")
ds = build_dataset(verbose=False)
daily    = ds["daily"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]
primary_credit = ctickers[0]

print(f"  {len(daily)} daily obs  {daily.index[0].date()} â†’ {daily.index[-1].date()}")
print(f"  Credit: {primary_credit}")

credit = daily[primary_credit].values

WINDOW = 252   # 1-year rolling window
STEP   = 5     # update weekly (every 5 trading days)

# â”€â”€ Rolling TE per sector â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print(f"\n[2] Computing rolling TE: window={WINDOW}d, step={STEP}d â€¦")
rolling_results = {}

for ticker in etickers:
    cache_f = CACHE / f"rolling_te_{ticker}_{primary_credit}.pkl"
    if cache_f.exists():
        print(f"  [cache] {ticker}")
        rolling_results[ticker] = pickle.load(open(cache_f, "rb"))
        continue

    print(f"  Computing {ticker} â€¦")
    eq = daily[ticker].values
    rte = rolling_te_pair(
        credit, eq,
        window=WINDOW, step=STEP,
        lag=1, k_emb=1, l_emb=1, k_nn=5,
        standardise=True, verbose=True,
    )
    # Map integer indices back to dates
    rte["dates"] = daily.index[rte["indices"]]
    rolling_results[ticker] = rte
    pickle.dump(rte, open(cache_f, "wb"))
    print(f"    {ticker} done: {len(rte['te_xy'])} windows")

# â”€â”€ Build a combined DataFrame â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[3] Building summary DataFrame â€¦")
te_c2e_df = {}
te_e2c_df = {}
net_df    = {}

for ticker, rte in rolling_results.items():
    idx = pd.DatetimeIndex(rte["dates"])
    te_c2e_df[ticker] = pd.Series(rte["te_xy"],   index=idx)
    te_e2c_df[ticker] = pd.Series(rte["te_yx"],   index=idx)
    net_df[ticker]    = pd.Series(rte["net_flow"], index=idx)

te_c2e_df = pd.DataFrame(te_c2e_df)
te_e2c_df = pd.DataFrame(te_e2c_df)
net_df    = pd.DataFrame(net_df)

te_c2e_df.to_csv(TABDIR / f"rolling_te_c2e_{primary_credit}.csv")
net_df.to_csv(TABDIR / f"rolling_te_net_{primary_credit}.csv")

# â”€â”€ Summary statistics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\nâ”€â”€ Rolling TE Summary Statistics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
for ticker in etickers:
    net = net_df[ticker].dropna()
    print(f"  {ticker:6s}: mean_net={net.mean():+.5f}  std={net.std():.5f}  "
          f"pct_positive={100*np.mean(net > 0):.1f}%  "
          f"max={net.max():.5f}  min={net.min():.5f}")

# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[4] Generating rolling TE figures â€¦")

# Fig 1: Individual sector panels â€” TE(crâ†’eq), TE(eqâ†’cr), net flow
fig, axes = plt.subplots(len(etickers), 1, figsize=(15, 4 * len(etickers)), sharex=True)

stress_legend = [
    mpatches.Patch(color=c, alpha=a, label=lbl)
    for s, e, lbl, c, a in STRESS_PERIODS
]

for ax, ticker in zip(axes, etickers):
    rte   = rolling_results[ticker]
    dates = pd.DatetimeIndex(rte["dates"])
    c2e   = rte["te_xy"]
    e2c   = rte["te_yx"]
    net   = rte["net_flow"]

    shade_stress(ax, min(net.min(), 0), max(c2e.max(), e2c.max()))

    ax.plot(dates, c2e, lw=1.2, color="steelblue", alpha=0.8, label="TE(creditâ†’equity)")
    ax.plot(dates, e2c, lw=1.2, color="salmon",    alpha=0.8, label="TE(equityâ†’credit)")
    ax.plot(dates, net, lw=1.5, color="black", ls="--", label="Net flow (câ†’e) âˆ’ (eâ†’c)")
    ax.axhline(0, color="gray", lw=0.5)

    ax.set_ylabel("TE (nats)", fontsize=8)
    ax.set_title(f"{ticker} â€” {SECTOR_NAMES.get(ticker, ticker)}", fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7, ncol=3)

axes[-1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
axes[-1].set_xlabel("Date")

# Add stress period legend to bottom panel
axes[-1].legend(loc="upper left", handles=stress_legend, fontsize=6, ncol=3,
                title="Stress periods (shading)")

fig.suptitle(
    f"Rolling Transfer Entropy: {primary_credit} â†” Sector Equity  (window={WINDOW}d, step={STEP}d)",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
fig.savefig(FIGDIR / "rolling_te_all_sectors.png", dpi=130, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/rolling_te_all_sectors.png")

# Fig 2: Net TE flow heatmap across all sectors and time
fig, ax = plt.subplots(figsize=(15, 4))
# Interpolate to common weekly index for heatmap
common_idx = pd.date_range(daily.index[WINDOW], daily.index[-1], freq="W")
net_interp = net_df.reindex(common_idx, method="ffill")
im = ax.imshow(
    net_interp.T.values,
    aspect="auto", cmap="RdBu", vmin=-0.02, vmax=0.02,
    extent=[0, len(common_idx), 0, len(etickers)],
)
ax.set_yticks(np.arange(len(etickers)) + 0.5)
ax.set_yticklabels(reversed(etickers))
n_ticks = 10
tick_pos = np.linspace(0, len(common_idx) - 1, n_ticks, dtype=int)
ax.set_xticks(tick_pos)
ax.set_xticklabels([common_idx[i].strftime("%Y") for i in tick_pos], rotation=45)
plt.colorbar(im, ax=ax, label="Net TE (creditâ†’equity) [nats]", shrink=0.8)
ax.set_title("Net Transfer Entropy Heatmap: Credit â†’ Equity\n(blue=credit leads, red=equity leads)",
             fontsize=10)
plt.tight_layout()
fig.savefig(FIGDIR / "rolling_te_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/rolling_te_heatmap.png")

print("\nâœ“ Phase 7 complete.")

