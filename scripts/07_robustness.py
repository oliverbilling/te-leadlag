"""
Phase 11: Robustness checks.
  (A) Lag sensitivity â€” does signal edge decay at higher lags?
  (B) Sub-period stability â€” pre/post 2015 split sample
  (C) Calendar-period breakdown (~4-year blocks)
  (D) Final verdict: robust vs fragile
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
from src.estimators import transfer_entropy
from src.signal import build_signal, backtest, build_naive_signal

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"
CACHE  = ROOT / "data" / "processed"

print("=" * 65)
print("PHASE 11: ROBUSTNESS CHECKS")
print("=" * 65)

# â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ds = build_dataset(verbose=False)
daily    = ds["daily"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]
primary_credit = ctickers[0]

# Pick first 2 sectors for detailed robustness (speed)
focus_sectors = etickers[:2]
print(f"\nFocus sectors for robustness: {focus_sectors}")
print(f"Data: {daily.index[0].date()} â†’ {daily.index[-1].date()}")

# â”€â”€ Load rolling TE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
rolling_results = {}
for ticker in etickers:
    cache_f = CACHE / f"rolling_te_{ticker}_{primary_credit}.pkl"
    if cache_f.exists():
        rolling_results[ticker] = pickle.load(open(cache_f, "rb"))

# â”€â”€ (A) Lag sensitivity â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[A] Lag sensitivity â€” TE(creditâ†’equity) across lag=1â€¦5")
print("    Theory predicts: strong at lag 1, decaying at higher lags")
print("    If highest TE is at lag 4, that suggests noise/overfitting\n")

LAG_VALS = [1, 2, 3, 4, 5]
lag_rows = []

credit = daily[primary_credit].values

for ticker in focus_sectors:
    eq = daily[ticker].values
    te_by_lag = []
    for lag in LAG_VALS:
        te = transfer_entropy(credit, eq, lag=lag, k_emb=1, l_emb=1, k_nn=5)
        te_by_lag.append(te)
    print(f"  {ticker}: " + "  ".join(f"lag{l}={v:.5f}" for l, v in zip(LAG_VALS, te_by_lag)))

    # Check if decaying
    is_decaying = te_by_lag[0] >= te_by_lag[2]  # lag1 >= lag3
    print(f"    â†’ {'âœ“ Decaying as expected' if is_decaying else 'âš  Not monotone-decaying â€” check for overfitting'}")

    for l, v in zip(LAG_VALS, te_by_lag):
        lag_rows.append({"Ticker": ticker, "Lag": l, "TE(creditâ†’equity)": v})

pd.DataFrame(lag_rows).to_csv(TABDIR / "lag_sensitivity.csv", index=False)

# â”€â”€ (B) Sub-period stability â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[B] Sub-period stability â€” pre/post 2015 split")
SPLIT = "2015-01-01"
pre  = daily[daily.index <  SPLIT]
post = daily[daily.index >= SPLIT]
print(f"  Pre-2015:  {len(pre)} obs  {pre.index[0].date()} â†’ {pre.index[-1].date()}")
print(f"  Post-2015: {len(post)} obs  {post.index[0].date()} â†’ {post.index[-1].date()}")

subperiod_rows = []
for ticker in focus_sectors:
    for period_name, df in [("Pre-2015", pre), ("Post-2015", post)]:
        cr = df[primary_credit].values
        eq = df[ticker].values
        te_c2e = transfer_entropy(cr, eq, lag=1, k_nn=5)
        te_e2c = transfer_entropy(eq, cr, lag=1, k_nn=5)
        net    = te_c2e - te_e2c
        print(f"  {ticker} {period_name}: TE(câ†’e)={te_c2e:.5f}  TE(eâ†’c)={te_e2c:.5f}  net={net:+.5f}")
        subperiod_rows.append({
            "Ticker": ticker, "Period": period_name, "N": len(cr),
            "TE(crâ†’eq)": te_c2e, "TE(eqâ†’cr)": te_e2c, "Net": net
        })

pd.DataFrame(subperiod_rows).to_csv(TABDIR / "subperiod_stability.csv", index=False)

# Check sign consistency
sp_df = pd.DataFrame(subperiod_rows)
for ticker in focus_sectors:
    sub = sp_df[sp_df["Ticker"] == ticker]
    nets = sub["Net"].values
    same_sign = (nets[0] > 0) == (nets[1] > 0)
    print(f"  {ticker}: sign consistent pre/post split? {'âœ“ Yes' if same_sign else 'âš  No â€” sign changes across periods'}")

# â”€â”€ (C) Calendar-period breakdown â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[C] Backtest performance by ~4-year calendar blocks")
TC_BPS = 10.0
blocks = [
    ("2006-2009", "2006-01-01", "2010-01-01"),
    ("2010-2013", "2010-01-01", "2014-01-01"),
    ("2014-2017", "2014-01-01", "2018-01-01"),
    ("2018-2021", "2018-01-01", "2022-01-01"),
    ("2022-pres", "2022-01-01", None),
]

block_rows = []
for ticker in focus_sectors:
    if ticker not in rolling_results:
        continue
    rte   = rolling_results[ticker]
    dates = pd.DatetimeIndex(rte["dates"])

    sig_full = build_signal(
        rte["te_xy"], dates, daily[primary_credit],
        te_threshold_pct=0.60, direction_window=20, smoothing_window=15,
    )
    eq_ret = daily[ticker]

    for blk_name, s, e in blocks:
        sub_sig = sig_full.loc[s:e] if e else sig_full.loc[s:]
        sub_ret = eq_ret.loc[s:e]   if e else eq_ret.loc[s:]

        if len(sub_sig.dropna()) < 50:
            print(f"  {ticker} {blk_name}: insufficient data ({len(sub_sig.dropna())} obs)")
            continue

        bt_blk = backtest(sub_sig, sub_ret, tc_bps=TC_BPS, label=f"{ticker}_{blk_name}")
        print(f"  {ticker} {blk_name}: Sh(net)={bt_blk['sharpe_net']:+.3f}  "
              f"CAGR={bt_blk['cagr_net']:+.2%}  DD={bt_blk['max_dd']:.2%}  "
              f"N={bt_blk['n_obs']}")
        block_rows.append({
            "Ticker": ticker, "Block": blk_name,
            "Sharpe_net": bt_blk["sharpe_net"],
            "CAGR_net": bt_blk["cagr_net"],
            "MaxDD": bt_blk["max_dd"],
            "N": bt_blk["n_obs"],
        })

pd.DataFrame(block_rows).to_csv(TABDIR / "calendar_blocks.csv", index=False)

# â”€â”€ (D) Final verdict â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n" + "=" * 65)
print("ROBUSTNESS VERDICT")
print("=" * 65)

blk_df = pd.DataFrame(block_rows)
if len(blk_df):
    for ticker in focus_sectors:
        sub = blk_df[blk_df["Ticker"] == ticker]
        if not len(sub): continue
        sh_vals = sub["Sharpe_net"].values
        positive_pct = 100 * np.mean(sh_vals > 0)
        range_sh = sh_vals.max() - sh_vals.min()
        print(f"\n  {ticker}:")
        print(f"    Sharpe by block: {[f'{v:+.2f}' for v in sh_vals]}")
        print(f"    Positive in {positive_pct:.0f}% of blocks")
        print(f"    Sharpe range: {range_sh:.2f}")
        if positive_pct >= 75 and range_sh < 1.5:
            verdict = "REASONABLY ROBUST â€” consistent positive Sharpe across periods"
        elif positive_pct >= 50:
            verdict = "MIXED â€” some periods work, some don't (regime-dependent)"
        else:
            verdict = "FRAGILE â€” majority of sub-periods are negative (likely overfitted)"
        print(f"    Verdict: {verdict}")

# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Lag sensitivity chart
lag_df = pd.DataFrame(lag_rows)
if len(lag_df):
    fig, ax = plt.subplots(figsize=(8, 4))
    for ticker in focus_sectors:
        sub = lag_df[lag_df["Ticker"] == ticker]
        ax.plot(sub["Lag"], sub["TE(creditâ†’equity)"], "o-", lw=2, ms=6, label=ticker)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("TE (credit â†’ equity) [nats]")
    ax.set_title("Lag Sensitivity â€” TE should decay at higher lags\n(if not, suspect overfitting/noise)", fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGDIR / "lag_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Figure saved: results/figures/lag_sensitivity.png")

# Calendar block Sharpe chart
if len(blk_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, ticker in enumerate(focus_sectors):
        sub = blk_df[blk_df["Ticker"] == ticker].set_index("Block")
        x = np.arange(len(sub)) + i * 0.3 - 0.15
        colors = ["steelblue" if v > 0 else "salmon" for v in sub["Sharpe_net"]]
        ax.bar(x, sub["Sharpe_net"], 0.3, color=colors, label=ticker, alpha=0.8)
    ax.axhline(0, color="black", lw=0.8)
    unique_blocks = blk_df["Block"].unique()
    ax.set_xticks(np.arange(len(unique_blocks)))
    ax.set_xticklabels(unique_blocks, rotation=20)
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("Sub-Period Net Sharpe by ~4-Year Blocks", fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(FIGDIR / "calendar_block_sharpe.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: results/figures/calendar_block_sharpe.png")

print("\nâœ“ Phase 11 complete.")

