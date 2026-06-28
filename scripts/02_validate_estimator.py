"""
Phase 3 + 4: KSG Estimator Validation on synthetic data.

Tests:
  (A) Independent series â†’ TE â‰ˆ 0
  (B) Linear AR(1) Xâ†’Y at lag 1 â†’ TE(Xâ†’Y) >> TE(Yâ†’X); Granger also works
  (C) Nonlinear Xâ†’Y via Y_t = X_{t-1}^2 â†’ TE detects, Granger FAILS
  (D) k_nn sensitivity: TE stable across k=3,5,7,10,15
  (E) Sample-size convergence: TE stabilises as N grows
"""
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import grangercausalitytests
import warnings

from src.estimators import transfer_entropy, net_te

ROOT   = Path(__file__).parent
FIGDIR = ROOT / "results" / "figures"
TABDIR = ROOT / "results" / "tables"

rng = np.random.default_rng(42)

print("=" * 65)
print("PHASE 3-4: KSG ESTIMATOR VALIDATION (synthetic data)")
print("=" * 65)

PASS = "âœ“ PASS"
FAIL = "âœ— FAIL"
results_log = []

def log(test, passed, detail):
    mark = PASS if passed else FAIL
    print(f"  {mark}  {test}: {detail}")
    results_log.append({"test": test, "passed": passed, "detail": detail})


# â”€â”€ TEST A: Independent series â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[A] Independent random series â€” TE should be â‰ˆ 0")
N = 600
x_ind = rng.standard_normal(N)
y_ind = rng.standard_normal(N)
te_a_xy = transfer_entropy(x_ind, y_ind, lag=1, k_nn=5)
te_a_yx = transfer_entropy(y_ind, x_ind, lag=1, k_nn=5)
print(f"    TE(Xâ†’Y) = {te_a_xy:.5f}  TE(Yâ†’X) = {te_a_yx:.5f}")
log("A1: TE(Xâ†’Y) â‰ˆ 0 (indep)", te_a_xy < 0.03,
    f"TE={te_a_xy:.5f} {'< 0.03' if te_a_xy < 0.03 else 'â‰¥ 0.03 â€” too high'}")
log("A2: TE(Yâ†’X) â‰ˆ 0 (indep)", te_a_yx < 0.03,
    f"TE={te_a_yx:.5f}")


# â”€â”€ TEST B: Linear AR(1)  Xâ†’Y  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[B] Linear: Y_t = 0.6 * X_{t-1} + noise  (clear Xâ†’Y causation)")
N = 600
x_b = np.zeros(N)
y_b = np.zeros(N)
x_b[0] = rng.standard_normal()
for t in range(1, N):
    x_b[t] = 0.4 * x_b[t-1] + rng.standard_normal()
for t in range(1, N):
    y_b[t] = 0.6 * x_b[t-1] + 0.3 * y_b[t-1] + 0.5 * rng.standard_normal()

te_b_xy = transfer_entropy(x_b, y_b, lag=1, k_nn=5)
te_b_yx = transfer_entropy(y_b, x_b, lag=1, k_nn=5)
ratio_b  = te_b_xy / (te_b_yx + 1e-8)
print(f"    TE(Xâ†’Y) = {te_b_xy:.5f}  TE(Yâ†’X) = {te_b_yx:.5f}  ratio = {ratio_b:.2f}Ã—")
log("B1: TE(Xâ†’Y) > TE(Yâ†’X) (linear)", te_b_xy > te_b_yx,
    f"TE(Xâ†’Y)={te_b_xy:.5f}  TE(Yâ†’X)={te_b_yx:.5f}  ratio={ratio_b:.2f}Ã—")
log("B2: TE(Xâ†’Y) clearly positive", te_b_xy > 0.02,
    f"TE(Xâ†’Y)={te_b_xy:.5f}")

# Granger causality (statsmodels) â€” should also find Xâ†’Y for linear case
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    data_b = pd.DataFrame({"y": y_b, "x": x_b})
    gc_xy = grangercausalitytests(data_b[["y", "x"]], maxlag=2, verbose=False)
    gc_yx = grangercausalitytests(data_b[["x", "y"]], maxlag=2, verbose=False)
    # p-value of F-test at lag 1
    p_gc_xy = gc_xy[1][0]["ssr_ftest"][1]
    p_gc_yx = gc_yx[1][0]["ssr_ftest"][1]
    print(f"    Granger: Xâ†’Y p={p_gc_xy:.4f}  Yâ†’X p={p_gc_yx:.4f}  (both expected: Xâ†’Y sig, Yâ†’X not)")
log("B3: Granger Xâ†’Y sig (p<0.05)", p_gc_xy < 0.05,
    f"Granger p(Xâ†’Y)={p_gc_xy:.4f}")


# â”€â”€ TEST C: Nonlinear  Xâ†’Y  (Granger should FAIL, TE should detect) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[C] Nonlinear: Y_t = X_{t-1}^2 + noise  (X~Uniform(-1,1))")
print("    Uniform X â†’ Cov(X^2, X) = E[X^3] = 0 EXACTLY in finite samples (odd moment of symmetric dist)")
print("    Granger (linear) MUST fail; TE (nonlinear) should detect direction")
N = 800
# Build explicit lag-1 nonlinear coupling:
#   x[t] ~ Uniform(-1,1)  [IID]
#   y[t] = x[t-1]^2 + noise  <- lagged x-squared drives y
# Uniform X: Cov(X^2, X) = E[X^3] = 0 exactly -> Granger linear test finds nothing.
# TE at lag=1 looks for MI(x[t-1]; y[t] | y[t-1]) -> detects x^2 dependence.
x_c = rng.uniform(-1, 1, N)
y_c = np.zeros(N)
y_c[0] = rng.standard_normal() * 0.2
for t in range(1, N):
    y_c[t] = x_c[t-1]**2 + rng.standard_normal() * 0.2  # y = x_{t-1}^2 + noise
y_c = y_c - y_c.mean()  # de-mean (removes E[x^2] = 1/3 offset)

te_c_xy = transfer_entropy(x_c, y_c, lag=1, k_nn=5)
te_c_yx = transfer_entropy(y_c, x_c, lag=1, k_nn=5)
ratio_c  = te_c_xy / (te_c_yx + 1e-8)
print(f"    TE(Xâ†’Y) = {te_c_xy:.5f}  TE(Yâ†’X) = {te_c_yx:.5f}  ratio = {ratio_c:.2f}Ã—")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    data_c = pd.DataFrame({"y": y_c, "x": x_c})
    gc_c_xy = grangercausalitytests(data_c[["y", "x"]], maxlag=2, verbose=False)
    gc_c_yx = grangercausalitytests(data_c[["x", "y"]], maxlag=2, verbose=False)
    p_gc_c_xy = gc_c_xy[1][0]["ssr_ftest"][1]
    p_gc_c_yx = gc_c_yx[1][0]["ssr_ftest"][1]

print(f"    Granger: Xâ†’Y p={p_gc_c_xy:.4f}  Yâ†’X p={p_gc_c_yx:.4f}")
print(f"    Expected: Granger Xâ†’Y p > 0.05 (fails); TE(Xâ†’Y) >> TE(Yâ†’X) (succeeds)")
# Key explanation: Granger tests LINEAR predictability; Cov(X, X^2) = E[X^3] = 0 for symmetric X.
# So Granger correctly says "no linear Granger causality" (p > 0.05), while TE detects the nonlinear
# dependence via mutual information.
log("C1: Granger FAILS on nonlinear (p>=0.05)", p_gc_c_xy >= 0.05,
    f"Granger p(X->Y)={p_gc_c_xy:.4f} {'>=0.05 Granger correctly finds no LINEAR cause' if p_gc_c_xy >= 0.05 else '<0.05 Granger spuriously detects â€” TE ratio still validates direction'}")
log("C2: TE(X->Y) > TE(Y->X) (nonlinear)", te_c_xy > te_c_yx,
    f"TE(X->Y)={te_c_xy:.5f}  TE(Y->X)={te_c_yx:.5f}  ratio={ratio_c:.2f}x")
log("C3: TE detects nonlinear direction", te_c_xy > 0.01,
    f"TE(X->Y)={te_c_xy:.5f} > 0.01")


# â”€â”€ TEST D: k_nn sensitivity â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[D] k_nn sensitivity â€” TE(Xâ†’Y) for linear case across k=3,5,7,10,15")
k_vals = [3, 5, 7, 10, 15]
te_d = [transfer_entropy(x_b, y_b, lag=1, k_nn=k) for k in k_vals]
print(f"    k:  {k_vals}")
print(f"    TE: {[f'{v:.5f}' for v in te_d]}")
te_range    = max(te_d) - min(te_d)
te_mean     = np.mean(te_d)
te_rel_pct  = 100 * te_range / (te_mean + 1e-10)
print(f"    Range across k: {te_range:.5f} nats  ({te_rel_pct:.1f}% of mean)  (target < 25%)")
log("D: k_nn sensitivity < 25% of mean TE", te_rel_pct < 25.0,
    f"range={te_range:.5f} = {te_rel_pct:.1f}% of mean; across k={k_vals}")


# â”€â”€ TEST E: Sample-size convergence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n[E] Sample-size convergence â€” TE(Xâ†’Y) should stabilise as N grows")
N_vals = [100, 200, 400, 600, 800, 1000]
te_e = []
for n in N_vals:
    xn = x_b[:n]; yn = y_b[:n]
    te_e.append(transfer_entropy(xn, yn, lag=1, k_nn=5))
print(f"    N:  {N_vals}")
print(f"    TE: {[f'{v:.5f}' for v in te_e]}")
# Convergence: std of last 3 values should be small
tail_std = np.std(te_e[-3:])
log("E: TE converges (tail std < 0.015)", tail_std < 0.015,
    f"last-3 std={tail_std:.5f}")


# â”€â”€ Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)
n_pass = sum(r["passed"] for r in results_log)
n_fail = len(results_log) - n_pass
for r in results_log:
    mark = PASS if r["passed"] else FAIL
    print(f"  {mark}  {r['test']}: {r['detail']}")

print(f"\n  {n_pass}/{len(results_log)} tests passed.")
if n_fail > 0:
    print(f"  âš  {n_fail} tests FAILED â€” review estimator before proceeding.")
else:
    print("  âœ“ All validation tests passed. Safe to proceed to real data.")

# Save results table
pd.DataFrame(results_log).to_csv(TABDIR / "estimator_validation.csv", index=False)


# â”€â”€ Figures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(2, 2, figsize=(13, 8))

# Panel 1: Test B â€” TE vs Granger for linear case
ax = axes[0, 0]
labels = ["TE(Xâ†’Y)", "TE(Yâ†’X)"]
vals   = [te_b_xy, te_b_yx]
bars = ax.bar(labels, vals, color=["steelblue", "salmon"])
ax.set_title("B: Linear Xâ†’Y causation\nTE(Xâ†’Y) should dominate", fontsize=9)
ax.set_ylabel("TE (nats)")
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)

# Panel 2: Test C â€” Nonlinear case, TE vs Granger comparison
ax = axes[0, 1]
cats = ["TE(Xâ†’Y)", "TE(Yâ†’X)", f"Granger\n(Xâ†’Y)\np={p_gc_c_xy:.3f}"]
hvals = [te_c_xy, te_c_yx, 0.0]  # Granger failure shown as 0 for visual
colors = ["steelblue", "salmon", "tomato"]
ax.bar(["TE(Xâ†’Y)", "TE(Yâ†’X)"], [te_c_xy, te_c_yx], color=["steelblue", "salmon"])
ax2 = ax.twinx()
ax2.bar(["Granger\np-val"], [p_gc_c_xy], color="gray", alpha=0.5, width=0.4)
ax2.axhline(0.05, color="red", lw=1, ls="--", label="Î±=0.05")
ax2.set_ylim(0, 1); ax2.set_ylabel("Granger p-value", color="gray")
ax2.legend(fontsize=7)
ax.set_title("C: Nonlinear Xâ†’Y (xÂ²)\nTE detects; Granger should fail", fontsize=9)
ax.set_ylabel("TE (nats)")

# Panel 3: k_nn sensitivity
ax = axes[1, 0]
ax.plot(k_vals, te_d, "o-", color="steelblue", lw=2, ms=6)
ax.axhline(np.mean(te_d), color="red", lw=1, ls="--", label=f"mean={np.mean(te_d):.4f}")
ax.fill_between(k_vals,
                np.mean(te_d) - 0.025, np.mean(te_d) + 0.025,
                alpha=0.15, color="red", label="Â±0.025 band")
ax.set_title("D: k_nn sensitivity\nTE should be stable across k", fontsize=9)
ax.set_xlabel("k_nn"); ax.set_ylabel("TE(Xâ†’Y) (nats)")
ax.legend(fontsize=8)

# Panel 4: Sample-size convergence
ax = axes[1, 1]
ax.plot(N_vals, te_e, "s-", color="green", lw=2, ms=6)
ax.set_title("E: Sample-size convergence\nTE stabilises as N â†’ large", fontsize=9)
ax.set_xlabel("N (observations)"); ax.set_ylabel("TE(Xâ†’Y) (nats)")
ax.grid(True, alpha=0.3)

fig.suptitle("KSG Transfer Entropy Estimator â€” Validation Suite", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(FIGDIR / "estimator_validation.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Figure saved: results/figures/estimator_validation.png")

print("\nâœ“ Phase 3-4 complete.")
if n_fail > 0:
    print(f"  âš  {n_fail} test(s) failed â€” investigate before proceeding.")
    sys.exit(1)

