"""
Politis-Romano stationary block bootstrap for TE significance testing.
Resamples the SOURCE series (preserving its autocorrelation) while keeping
the TARGET fixed, to build a null distribution of TE under independence.
"""
import numpy as np
from src.estimators import transfer_entropy


# ── Politis-Romano bootstrap ──────────────────────────────────────────────────
def stationary_block_bootstrap(data: np.ndarray,
                                mean_block_length: float,
                                n_replicates: int,
                                rng: np.random.Generator = None) -> np.ndarray:
    """
    Generate bootstrap replicates of `data` using the Politis-Romano
    stationary block bootstrap.

    Block lengths are geometrically distributed with mean L = mean_block_length.
    Probability of starting a new block: p = 1/L.

    Returns array of shape (N, n_replicates).
    """
    rng = rng or np.random.default_rng()
    N = len(data)
    p = 1.0 / max(mean_block_length, 1.0)

    replicates = np.empty((N, n_replicates), dtype=data.dtype)

    for b in range(n_replicates):
        # Vectorised implementation:
        # 1. For each time step, decide whether to start a new block (Bernoulli(p)).
        # 2. Find the block-start indices; at each new block draw a random start position.
        # 3. Compute the offset within each block; index into data with wrap-around.

        new_block = rng.random(N) < p
        new_block[0] = True  # first step always starts a fresh block

        block_starts  = np.where(new_block)[0]
        start_pos     = rng.integers(0, N, size=len(block_starts))

        # For each time t, find which block it belongs to
        block_ids = np.searchsorted(block_starts, np.arange(N), side="right") - 1
        offsets   = np.arange(N) - block_starts[block_ids]
        positions = (start_pos[block_ids] + offsets) % N

        replicates[:, b] = data[positions]

    return replicates


# ── TE null distribution ──────────────────────────────────────────────────────
def te_null_distribution(x: np.ndarray, y: np.ndarray,
                          n_bootstrap: int = 499,
                          mean_block_length: float = None,
                          lag: int = 1,
                          k_emb: int = 1, l_emb: int = 1,
                          k_nn: int = 5,
                          rng: np.random.Generator = None,
                          verbose: bool = False) -> np.ndarray:
    """
    Build a bootstrap null distribution for TE(X→Y).

    The SOURCE (x) is resampled with the block bootstrap — this preserves
    x's autocorrelation while destroying the x→y dependence.
    The target (y) is kept fixed.

    Returns array of n_bootstrap TE values under the null H₀: TE(X→Y) = 0.
    """
    N = len(x)
    rng = rng or np.random.default_rng()

    # Default block length: sqrt(N) is a standard heuristic
    if mean_block_length is None:
        mean_block_length = max(int(np.sqrt(N)), 2)

    x_replicates = stationary_block_bootstrap(x, mean_block_length, n_bootstrap, rng=rng)

    null_te = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        null_te[b] = transfer_entropy(
            x_replicates[:, b], y,
            lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn
        )
        if verbose and (b + 1) % 50 == 0:
            print(f"    Bootstrap {b+1}/{n_bootstrap}")

    return null_te


def compute_pvalue(observed_te: float, null_distribution: np.ndarray) -> float:
    """p-value = fraction of null draws ≥ observed TE."""
    return float(np.mean(null_distribution >= observed_te))


# ── Benjamini-Hochberg FDR correction ────────────────────────────────────────
def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Apply Benjamini-Hochberg FDR correction.

    Returns boolean array: True where H₀ is rejected after correction.
    """
    n = len(pvalues)
    order   = np.argsort(pvalues)
    sorted_p = pvalues[order]

    # BH threshold: p_i ≤ (i/n) * alpha  (i is 1-indexed rank)
    thresholds = (np.arange(1, n + 1) / n) * alpha
    below      = sorted_p <= thresholds

    # Find the largest k where H₀ is rejected; reject all ≤ k
    if not np.any(below):
        rejected_sorted = np.zeros(n, dtype=bool)
    else:
        max_k = np.where(below)[0].max()
        rejected_sorted = np.arange(n) <= max_k

    # Un-sort
    rejected = np.empty(n, dtype=bool)
    rejected[order] = rejected_sorted
    return rejected


# ── Full sector analysis ──────────────────────────────────────────────────────
def run_sector_significance(credit_series: np.ndarray,
                             equity_dict: dict,
                             n_bootstrap: int = 499,
                             lag: int = 1, k_emb: int = 1, l_emb: int = 1,
                             k_nn: int = 5,
                             alpha: float = 0.05,
                             rng: np.random.Generator = None,
                             verbose: bool = True) -> list:
    """
    For each sector equity series in equity_dict:
      - Compute observed TE(credit→equity) and TE(equity→credit)
      - Run bootstrap test (n_bootstrap resamples)
      - Return results as list of dicts

    equity_dict: {ticker: 1D array}
    """
    from tqdm import tqdm
    rng = rng or np.random.default_rng(42)
    sectors = list(equity_dict.keys())
    results = []

    for ticker in sectors:
        eq = equity_dict[ticker]
        cr = credit_series

        if verbose: print(f"\n  [{ticker}] Computing TE …")

        te_c2e = transfer_entropy(cr, eq, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)
        te_e2c = transfer_entropy(eq, cr, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)
        net    = te_c2e - te_e2c

        if verbose:
            print(f"    TE(credit→{ticker}) = {te_c2e:.5f} nats")
            print(f"    TE({ticker}→credit) = {te_e2c:.5f} nats")
            print(f"    Net flow           = {net:+.5f} nats")
            print(f"    Running {n_bootstrap} bootstrap resamples …")

        null_c2e = te_null_distribution(
            cr, eq, n_bootstrap=n_bootstrap,
            lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn, rng=rng
        )
        null_e2c = te_null_distribution(
            eq, cr, n_bootstrap=n_bootstrap,
            lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn, rng=rng
        )

        p_c2e = compute_pvalue(te_c2e, null_c2e)
        p_e2c = compute_pvalue(te_e2c, null_e2c)

        if verbose:
            print(f"    p(credit→{ticker}) = {p_c2e:.3f}  p({ticker}→credit) = {p_e2c:.3f}")

        results.append({
            "ticker": ticker,
            "te_c2e": te_c2e, "te_e2c": te_e2c, "net_flow": net,
            "p_c2e": p_c2e,   "p_e2c": p_e2c,
            "null_c2e": null_c2e, "null_e2c": null_e2c,
        })

    # BH correction on credit→equity p-values (primary direction)
    pvals = np.array([r["p_c2e"] for r in results])
    rejected_bh = benjamini_hochberg(pvals, alpha=alpha)
    for i, r in enumerate(results):
        r["sig_raw"]  = r["p_c2e"] < alpha
        r["sig_bh"]   = bool(rejected_bh[i])

    return results
