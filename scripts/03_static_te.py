"""
Phase 5-6: Static TE analysis across all sectors + bootstrap significance.
Uses daily data for power (more observations = tighter null distribution).
"""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

from src.data import build_dataset
from src.bootstrap import run_sector_significance
from src.estimators import transfer_entropy

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"
CACHE  = ROOT / "data" / "processed"

print("=" * 65)
print("PHASE 5-6: STATIC TE + BOOTSTRAP SIGNIFICANCE (daily data)")
print("=" * 65)

# â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[1] Loading dataset â€¦")
ds = build_dataset(verbose=False)
daily    = ds["daily"]
etickers = ds["equity_tickers"]
ctickers = ds["credit_tickers"]

# Primary credit series
primary_credit = ctickers[0]  # BAA10Y
print(f"  Using {primary_credit} as primary credit series")
print(f"  Daily data: {len(daily)} obs  {daily.index[0].date()} â†’ {daily.index[-1].date()}")

equity_dict = {t: daily[t].values for t in etickers}

# â”€â”€ Static TE â€” loop over all credit series â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from src.data import SECTOR_NAMES

all_credit_results = {}

for credit_ticker in ctickers:
    credit = daily[credit_ticker].values
    print(f"\n[2] Static TE â€” {credit_ticker}  (N={len(credit)}, 99 bootstrap replicates)")
    cache_path = CACHE / f"static_te_results_{credit_ticker}_99.pkl"
    if cache_path.exists():
        print("  [cache] Loading â€¦")
        results = pickle.load(open(cache_path, "rb"))
    else:
        rng = np.random.default_rng(42)
        results = run_sector_significance(
            credit_series=credit,
            equity_dict=equity_dict,
            n_bootstrap=99,
            lag=1, k_emb=1, l_emb=1, k_nn=5,
            alpha=0.05,
            rng=rng,
            verbose=True,
        )
        pickle.dump(results, open(cache_path, "wb"))
        print("  Results cached.")
    all_credit_results[credit_ticker] = results

    # â”€â”€ Summary table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\nâ”€â”€ {credit_ticker} Static TE Results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
    rows = []
    for r in results:
        rows.append({
            "Credit":          credit_ticker,
            "Ticker":          r["ticker"],
            "Sector":          SECTOR_NAMES.get(r["ticker"], r["ticker"]),
            "TE(cr->eq)":      f"{r['te_c2e']:.5f}",
            "TE(eq->cr)":      f"{r['te_e2c']:.5f}",
            "Net flow":        f"{r['net_flow']:+.5f}",
            "p(cr->eq)":       f"{r['p_c2e']:.3f}",
            "p(eq->cr)":       f"{r['p_e2c']:.3f}",
            "Sig (a=5%)?":     "Yes" if r["sig_raw"] else "No",
            "Sig (BH-5%)?":    "Yes" if r["sig_bh"]  else "No",
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(TABDIR / f"static_te_results_{credit_ticker}.csv", index=False)
    print(tbl[["Ticker","Sector","TE(cr->eq)","TE(eq->cr)","Net flow",
               "p(cr->eq)","Sig (a=5%)?","Sig (BH-5%)?"]].to_string(index=False))

    n_sig_raw = sum(r["sig_raw"] for r in results)
    n_sig_bh  = sum(r["sig_bh"]  for r in results)
    print(f"\n  Significant (raw 5%):  {n_sig_raw}/{len(results)} sectors")
    print(f"  Significant (BH-5%):   {n_sig_bh}/{len(results)} sectors")

    for r in results:
        net = r["net_flow"]
        verdict = (
            "Credit LEADS equity" if (net > 0 and r["sig_raw"])
            else "Equity leads credit"  if net < 0
            else "Near-zero net flow"
        )
        sig_str = f"raw={'Yes' if r['sig_raw'] else 'No'}  BH={'Yes' if r['sig_bh'] else 'No'}"
        print(f"  {r['ticker']:6s}: net={net:+.5f}  {sig_str}  -> {verdict}")

# Also save combined table
combined_rows = []
for ct, results in all_credit_results.items():
    for r in results:
        combined_rows.append({
            "Credit": ct, "Ticker": r["ticker"],
            "Sector": SECTOR_NAMES.get(r["ticker"], r["ticker"]),
            "te_c2e": r["te_c2e"], "te_e2c": r["te_e2c"],
            "net_flow": r["net_flow"], "p_c2e": r["p_c2e"],
            "sig_raw": r["sig_raw"], "sig_bh": r["sig_bh"],
        })
pd.DataFrame(combined_rows).to_csv(TABDIR / "static_te_results.csv", index=False)

# Use primary credit for figures
results      = all_credit_results[primary_credit]
credit       = daily[primary_credit].values

# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Fig 1: Side-by-side net TE for both credit series
n_credit = len(ctickers)
fig, axes = plt.subplots(1, n_credit, figsize=(7 * n_credit, 5), sharey=False)
if n_credit == 1:
    axes = [axes]

for ax, ct in zip(axes, ctickers):
    res_ct = all_credit_results[ct]
    tickers_list = [r["ticker"] for r in res_ct]
    net_vals     = [r["net_flow"] for r in res_ct]
    colors       = ["steelblue" if v > 0 else "salmon" for v in net_vals]
    ax.bar(tickers_list, net_vals, color=colors, alpha=0.8, edgecolor="black", lw=0.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"Net TE flow â€” {ct}\n(positive = credit leads equity)", fontsize=9)
    ax.set_ylabel("Net TE (nats)" if ct == ctickers[0] else "")
    for i, (r, v) in enumerate(zip(res_ct, net_vals)):
        p_str = f"p={r['p_c2e']:.2f}" + ("*" if r["sig_raw"] else "")
        ax.text(i, v + (0.0002 if v >= 0 else -0.0008), p_str,
                ha="center", fontsize=7)

fig.suptitle("Static Transfer Entropy â€” Credit vs Equity Sectors", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(FIGDIR / "static_te_barchart.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Figure saved: results/figures/static_te_barchart.png")

# Fig 2: Absolute TE values for primary credit
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
tickers_list = [r["ticker"] for r in results]
te_c2e_vals  = [r["te_c2e"] for r in results]
te_e2c_vals  = [r["te_e2c"] for r in results]
x_pos = np.arange(len(tickers_list)); width = 0.35
ax = axes[0]
ax.bar(x_pos - width/2, te_c2e_vals, width, label="TE(credit->equity)", color="steelblue", alpha=0.8)
ax.bar(x_pos + width/2, te_e2c_vals, width, label="TE(equity->credit)", color="salmon",    alpha=0.8)
ax.set_xticks(x_pos); ax.set_xticklabels(tickers_list)
ax.set_ylabel("Transfer Entropy (nats)")
ax.set_title(f"Static TE â€” {primary_credit}\n(N={len(credit)})", fontsize=9)
ax.legend(fontsize=8)
for i, r in enumerate(results):
    if r["sig_bh"]:
        ax.annotate("*BH", (i, max(r["te_c2e"], r["te_e2c"]) + 0.0005),
                    ha="center", fontsize=7, color="darkblue")

# Cross-credit comparison of net flow
ax2 = axes[1]
x_pos = np.arange(len(tickers_list)); width = 0.35 / max(n_credit - 1, 1) * 2
bar_w = 0.35
offsets = np.linspace(-bar_w*(n_credit-1)/2, bar_w*(n_credit-1)/2, n_credit)
cmap = ["steelblue", "darkorange", "green"]
for j, ct in enumerate(ctickers):
    net_v = [r["net_flow"] for r in all_credit_results[ct]]
    ax2.bar(x_pos + offsets[j], net_v, bar_w, label=ct, color=cmap[j % len(cmap)], alpha=0.75, edgecolor="k", lw=0.4)
ax2.axhline(0, color="black", lw=0.8)
ax2.set_xticks(x_pos); ax2.set_xticklabels(tickers_list)
ax2.set_ylabel("Net TE flow (nats)")
ax2.set_title("Net TE: credit vs equity (cross-credit comparison)\n(positive = credit leads)", fontsize=9)
ax2.legend(fontsize=8)

fig.suptitle("Static Transfer Entropy Analysis", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(FIGDIR / "static_te_detail.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Figure saved: results/figures/static_te_detail.png")

# Fig 3: Null distributions for significant sectors
sig_sectors = [r for r in results if r["sig_raw"]]
if sig_sectors:
    n_sig = len(sig_sectors)
    fig, axes_s = plt.subplots(1, n_sig, figsize=(5 * n_sig, 4))
    if n_sig == 1:
        axes_s = [axes_s]
    for ax, r in zip(axes_s, sig_sectors):
        null = r["null_c2e"]
        obs  = r["te_c2e"]
        ax.hist(null, bins=40, color="lightgray", edgecolor="gray", alpha=0.8, label="Null (bootstrap)")
        ax.axvline(obs, color="steelblue", lw=2, label=f"Observed TE={obs:.5f}")
        p_str = f"p={r['p_c2e']:.3f}" + (" *" if r["sig_raw"] else "")
        ax.set_title(f"{r['ticker']} ({SECTOR_NAMES.get(r['ticker'], '')})\n{p_str}", fontsize=9)
        ax.set_xlabel("TE (nats)"); ax.legend(fontsize=7)
    fig.suptitle(f"Bootstrap Null Distributions â€” {primary_credit}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGDIR / "bootstrap_null_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: results/figures/bootstrap_null_distributions.png")
else:
    print(f"\n  NOTE: No sectors significant at raw 5% for {primary_credit}.")
    print("  Regime analysis and rolling TE may still reveal conditional signal.")

print("\nâœ“ Phase 5-6 complete.")

