"""
Phase 9-10: Signal construction and backtest with realistic costs.
Diagnoses turnover, applies signal smoothing, runs parameter grid,
benchmarks against naive credit-direction strategy.
"""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.data import build_dataset, SECTOR_NAMES
from src.signal import (
    build_signal, backtest, build_naive_signal, parameter_grid
)

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"
CACHE  = ROOT / "data" / "processed"

print("=" * 65)
print("PHASE 9-10: SIGNAL CONSTRUCTION & BACKTEST")
print("=" * 65)

# â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ds = build_dataset(verbose=False)
daily    = ds["daily"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]
primary_credit = ctickers[0]
print(f"\nCredit series: {primary_credit}")

# â”€â”€ Load rolling TE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("[1] Loading rolling TE results â€¦")
rolling_results = {}
for ticker in etickers:
    cache_f = CACHE / f"rolling_te_{ticker}_{primary_credit}.pkl"
    if cache_f.exists():
        rolling_results[ticker] = pickle.load(open(cache_f, "rb"))
    else:
        print(f"  âš  {ticker}: no rolling TE cache found â€” run phase5_rolling_te.py")

# â”€â”€ Build signal and run initial backtest (diagnose turnover first) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[2] Signal construction + turnover diagnosis â€¦")
print("    (Initial: no smoothing, threshold=0.6)")

TC_BPS = 10.0  # 10 bps one-way

all_results = {}

for ticker in etickers:
    if ticker not in rolling_results:
        continue
    rte   = rolling_results[ticker]
    dates = pd.DatetimeIndex(rte["dates"])
    te_xy = rte["te_xy"]

    eq_ret  = daily[ticker]
    cr_chg  = daily[primary_credit]

    # â”€â”€ Initial signal (no smoothing) to diagnose turnover
    sig_raw = build_signal(
        te_xy, dates, cr_chg,
        te_threshold_pct=0.60,
        direction_window=20,
        smoothing_window=1,  # NO smoothing initially
    )
    bt_raw = backtest(sig_raw, eq_ret, tc_bps=TC_BPS, label=f"{ticker}_raw")

    print(f"\n  {ticker} â€” {SECTOR_NAMES.get(ticker, '')} (NO smoothing)")
    print(f"    Sharpe (gross/net): {bt_raw['sharpe_gross']:.3f} / {bt_raw['sharpe_net']:.3f}")
    print(f"    CAGR (net): {bt_raw['cagr_net']:.2%}")
    print(f"    Annualised turnover: {bt_raw['turnover_annual']:.1f}Ã—")
    print(f"    TC as % of gross PnL: {bt_raw['tc_as_pct_gross']:.1%}")

    if bt_raw["turnover_annual"] > 20:
        print(f"    âš  TURNOVER TOO HIGH ({bt_raw['turnover_annual']:.1f}Ã—) â€” costs eat {bt_raw['tc_as_pct_gross']:.0%} of gross PnL")
        print(f"    â†’ Applying smoothing (window=15d) to fix â€¦")

    # â”€â”€ Smoothed signal (this is the real signal)
    sig = build_signal(
        te_xy, dates, cr_chg,
        te_threshold_pct=0.60,
        direction_window=20,
        smoothing_window=15,
    )
    bt = backtest(sig, eq_ret, tc_bps=TC_BPS, label=f"{ticker}_smoothed")

    print(f"\n  {ticker} â€” smoothed signal (window=15d):")
    print(f"    Sharpe (gross/net): {bt['sharpe_gross']:.3f} / {bt['sharpe_net']:.3f}")
    print(f"    CAGR (net): {bt['cagr_net']:.2%}")
    print(f"    Max Drawdown: {bt['max_dd']:.2%}")
    print(f"    Hit rate: {bt['hit_rate']:.2%}")
    print(f"    Annualised turnover: {bt['turnover_annual']:.1f}Ã—")
    print(f"    TC as % of gross PnL: {bt['tc_as_pct_gross']:.1%}")

    # â”€â”€ Naive benchmark (credit direction only, no TE filter)
    sig_naive = build_naive_signal(cr_chg, direction_window=20, smoothing_window=15)
    bt_naive  = backtest(sig_naive, eq_ret, tc_bps=TC_BPS, label=f"{ticker}_naive")

    print(f"\n  {ticker} â€” naive credit-direction benchmark:")
    print(f"    Sharpe (gross/net): {bt_naive['sharpe_gross']:.3f} / {bt_naive['sharpe_net']:.3f}")
    print(f"    TE value-add (net Sharpe delta): {bt['sharpe_net'] - bt_naive['sharpe_net']:+.3f}")

    all_results[ticker] = {
        "signal": sig, "bt_raw": bt_raw, "bt": bt, "bt_naive": bt_naive,
        "te_xy": te_xy, "te_dates": dates,
    }

# â”€â”€ Parameter grid search â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[3] Parameter grid search (threshold Ã— smoothing window) â€¦")
print("    (Running for first sector with rolling TE available)")

grid_ticker = etickers[0] if etickers else None
if grid_ticker and grid_ticker in rolling_results:
    rte   = rolling_results[grid_ticker]
    dates = pd.DatetimeIndex(rte["dates"])
    eq_ret = daily[grid_ticker]
    cr_chg = daily[primary_credit]

    grid_df = parameter_grid(
        rte["te_xy"], dates, cr_chg, eq_ret, tc_bps=TC_BPS,
        thresholds=[0.40, 0.50, 0.60, 0.70, 0.80],
        smoothing_windows=[5, 10, 15, 20, 30],
        direction_window=20,
    )
    print(f"\n  Top 10 parameter combinations for {grid_ticker} by net Sharpe:")
    print(grid_df.head(10).to_string(index=False,
          float_format=lambda x: f"{x:.4f}" if abs(x) < 100 else f"{x:.1f}"))

    grid_df.to_csv(TABDIR / f"param_grid_{grid_ticker}.csv", index=False)

    # Check that the best parameter isn't an isolated spike
    best = grid_df.iloc[0]
    print(f"\n  Best params: threshold={best['threshold']:.2f}, smooth={best['smooth_window']:.0f}d")
    print(f"  Checking neighbouring parameters â€¦")
    neighbors = grid_df[
        (grid_df["threshold"].between(best["threshold"] - 0.1, best["threshold"] + 0.1)) &
        (grid_df["smooth_window"].between(best["smooth_window"] - 5, best["smooth_window"] + 5))
    ]
    print(f"  {len(neighbors)} neighbours of best params:")
    print(neighbors[["threshold","smooth_window","sharpe_net","turnover"]].to_string(index=False))
    neighbour_sharpes = neighbors["sharpe_net"].dropna()
    if neighbour_sharpes.std() < 0.15:
        print(f"  â†’ Parameters look STABLE (neighbour std={neighbour_sharpes.std():.3f}) âœ“")
    else:
        print(f"  â†’ Parameters may be overfitted (neighbour std={neighbour_sharpes.std():.3f}) âš ")

# â”€â”€ Summary table across sectors â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\nâ”€â”€ Backtest Summary â€” All Sectors â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
print(f"  {'Ticker':8s}  {'Sh(gross)':>9s}  {'Sh(net)':>7s}  {'CAGR(net)':>9s}  "
      f"{'MaxDD':>6s}  {'Hit%':>5s}  {'Turnover':>9s}  {'TC%gross':>8s}  {'Naive Sh':>9s}  {'TE add':>7s}")
print("-" * 105)

summary_rows = []
for ticker, res in all_results.items():
    bt = res["bt"]
    bn = res["bt_naive"]
    print(f"  {ticker:8s}  {bt['sharpe_gross']:+9.3f}  {bt['sharpe_net']:+7.3f}  "
          f"{bt['cagr_net']:+9.2%}  {bt['max_dd']:+6.2%}  "
          f"{bt['hit_rate']:5.1%}  {bt['turnover_annual']:9.1f}Ã—  "
          f"{bt['tc_as_pct_gross']:8.1%}  {bn['sharpe_net']:+9.3f}  "
          f"{bt['sharpe_net'] - bn['sharpe_net']:+7.3f}")
    summary_rows.append({
        "Ticker": ticker, "Sector": SECTOR_NAMES.get(ticker,""),
        "Sharpe_gross": bt["sharpe_gross"], "Sharpe_net": bt["sharpe_net"],
        "CAGR_net": bt["cagr_net"], "MaxDD": bt["max_dd"],
        "HitRate": bt["hit_rate"], "Turnover": bt["turnover_annual"],
        "TC_pct_gross": bt["tc_as_pct_gross"],
        "Naive_Sharpe": bn["sharpe_net"],
        "TE_value_add": bt["sharpe_net"] - bn["sharpe_net"],
    })

pd.DataFrame(summary_rows).to_csv(TABDIR / "backtest_summary.csv", index=False)
print(f"\n  Table saved: results/tables/backtest_summary.csv")

# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[4] Generating backtest figures â€¦")

# Fig 1: Cumulative PnL for all sectors
fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
for ax, ticker in zip(axes.flat, etickers):
    if ticker not in all_results:
        ax.set_visible(False)
        continue
    res = all_results[ticker]
    cum_net   = res["bt"]["series"]["cum_net"]
    cum_naive = res["bt_naive"]["series"]["cum_net"]

    ax.plot(cum_net.index,   cum_net.values,   lw=1.5, color="steelblue", label=f"TE-gated (net)")
    ax.plot(cum_naive.index, cum_naive.values, lw=1.0, color="gray",      label="Naive (net)", ls="--")
    ax.axhline(1.0, color="black", lw=0.5)
    sh_te    = res["bt"]["sharpe_net"]
    sh_naive = res["bt_naive"]["sharpe_net"]
    ax.set_title(
        f"{ticker} â€” {SECTOR_NAMES.get(ticker,'')}\n"
        f"Sh(TE)={sh_te:.3f}  Sh(naive)={sh_naive:.3f}  Î”={sh_te-sh_naive:+.3f}",
        fontsize=8
    )
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylabel("Cumulative return", fontsize=7)
    ax.grid(True, alpha=0.25)

fig.suptitle(f"Cumulative Net P&L: TE-Gated vs Naive ({TC_BPS}bps TC)",
             fontsize=12, fontweight="bold")
fig.autofmt_xdate()
plt.tight_layout()
fig.savefig(FIGDIR / "backtest_cumulative.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/backtest_cumulative.png")

# Fig 2: Sharpe comparison bar chart
if all_results:
    tickers_l  = list(all_results.keys())
    sh_te_l    = [all_results[t]["bt"]["sharpe_net"]    for t in tickers_l]
    sh_naive_l = [all_results[t]["bt_naive"]["sharpe_net"] for t in tickers_l]

    x = np.arange(len(tickers_l))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, sh_te_l,    w, label="TE-gated (net)", color="steelblue", alpha=0.8)
    ax.bar(x + w/2, sh_naive_l, w, label="Naive credit dir (net)", color="gray", alpha=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(tickers_l)
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title(f"Net Sharpe: TE-Gated vs Naive ({TC_BPS}bps TC)", fontsize=10)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGDIR / "backtest_sharpe_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: results/figures/backtest_sharpe_comparison.png")

if grid_ticker and grid_ticker in rolling_results:
    # Fig 3: Grid search heatmap
    pivot = grid_df.pivot(index="smooth_window", columns="threshold", values="sharpe_net")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=pivot.values.min(), vmax=pivot.values.max())
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(int))
    ax.set_xlabel("TE Threshold (percentile)")
    ax.set_ylabel("Smoothing Window (days)")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Net Sharpe")
    ax.set_title(f"Parameter Grid â€” Net Sharpe ({grid_ticker}, {TC_BPS}bps TC)", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGDIR / "param_grid_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: results/figures/param_grid_heatmap.png")

print("\nâœ“ Phase 9-10 complete.")

