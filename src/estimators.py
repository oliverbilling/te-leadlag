"""
KSG mutual-information and transfer-entropy estimators.
Implements Algorithm 1 from Kraskov, Stögbauer & Grassberger (2004).
No black-box MI libraries — built from first principles using scipy cKDTree.
"""
import numpy as np
from scipy.special import digamma
from scipy.spatial import cKDTree


# ── KSG Mutual Information ────────────────────────────────────────────────────
def ksg_mi(x: np.ndarray, y: np.ndarray, k_nn: int = 5) -> float:
    """
    KSG estimator of I(X; Y) in nats.

    For each point i:
      1. Find the k-th nearest neighbour in joint space Z = [X, Y] (Chebyshev norm).
      2. eps_i  = that Chebyshev distance.
      3. nx_i   = #{j ≠ i : ‖x_j − x_i‖_∞ < eps_i}
      4. ny_i   = #{j ≠ i : ‖y_j − y_i‖_∞ < eps_i}
    MI ≈ ψ(k) − ⟨ψ(nx+1) + ψ(ny+1)⟩ + ψ(N)

    x, y : (N,) or (N, d) arrays of equal length.
    Returns MI in nats ≥ 0.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float)).T if np.ndim(x) == 1 else np.asarray(x, dtype=float)
    y = np.atleast_2d(np.asarray(y, dtype=float)).T if np.ndim(y) == 1 else np.asarray(y, dtype=float)

    N = len(x)
    assert len(y) == N, "x and y must have the same number of rows."
    assert N > k_nn + 2, f"Need N > k_nn + 2, got N={N}, k_nn={k_nn}."

    xy = np.hstack([x, y])

    # k+1 because index 0 is the point itself (distance 0)
    tree_xy = cKDTree(xy)
    dists, _ = tree_xy.query(xy, k=k_nn + 1, p=np.inf, workers=1)
    eps = dists[:, k_nn]  # distance to the k-th NN (0-indexed: col 0 = self)

    # Guard against degenerate cases (repeated points)
    eps = np.where(eps == 0.0, 1e-15, eps)

    # Count marginal neighbours strictly closer than eps.
    # query_ball_point with r = nextafter(eps, -inf) gives strict <.
    eps_strict = np.nextafter(eps, -np.inf)

    tree_x = cKDTree(x)
    tree_y = cKDTree(y)

    # return_length=True returns an int array; workers=-1 uses all cores for ball counting
    nx = np.asarray(
        tree_x.query_ball_point(x, r=eps_strict, p=np.inf, return_length=True, workers=-1), dtype=float
    ) - 1  # subtract self

    ny = np.asarray(
        tree_y.query_ball_point(y, r=eps_strict, p=np.inf, return_length=True, workers=-1), dtype=float
    ) - 1

    # Clip to 0 (shouldn't be negative, but guard float edge cases)
    nx = np.maximum(nx, 0.0)
    ny = np.maximum(ny, 0.0)

    mi = digamma(k_nn) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(N)
    return max(float(mi), 0.0)


# ── Transfer Entropy ──────────────────────────────────────────────────────────
def _build_te_states(x: np.ndarray, y: np.ndarray,
                     lag: int, k_emb: int, l_emb: int):
    """
    Build aligned state-vector arrays for TE(X → Y).

    At time t:
      y_future(t) = y[t]
      y_past(t)   = (y[t−1], …, y[t−l_emb])
      x_past(t)   = (x[t−lag], …, x[t−lag−k_emb+1])

    max_delay = max(l_emb, lag + k_emb − 1)
    t runs from max_delay to N−1  →  n = N − max_delay valid rows.
    """
    N = len(x)
    max_delay = max(l_emb, lag + k_emb - 1)
    n = N - max_delay

    y_future = y[max_delay:]                                     # shape (n,)

    # y_past[:, i] = y[t − 1 − i]  for i = 0 … l_emb−1
    y_past = np.column_stack(
        [y[max_delay - 1 - i: N - 1 - i] for i in range(l_emb)]
    )  # (n, l_emb)

    # x_past[:, i] = x[t − lag − i]  for i = 0 … k_emb−1
    x_past = np.column_stack(
        [x[max_delay - lag - i: N - lag - i] for i in range(k_emb)]
    )  # (n, k_emb)

    return y_future, y_past, x_past, n


def transfer_entropy(x: np.ndarray, y: np.ndarray,
                     lag: int = 1,
                     k_emb: int = 1, l_emb: int = 1,
                     k_nn: int = 5) -> float:
    """
    Transfer entropy TE(X → Y) in nats, using the KSG estimator.

    TE(X→Y) = I([X_past, Y_past]; Y_future) − I(Y_past; Y_future)

    Parameters
    ----------
    x, y    : 1-D arrays of equal length (stationary series)
    lag     : how many steps ahead Y is relative to X (default 1)
    k_emb   : embedding dimension for X_past
    l_emb   : embedding dimension for Y_past
    k_nn    : number of nearest neighbours for KSG

    Returns TE ≥ 0 (nats).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.ndim == 1 and y.ndim == 1, "x and y must be 1-D."
    assert len(x) == len(y), "x and y must have the same length."

    y_future, y_past, x_past, n = _build_te_states(x, y, lag, k_emb, l_emb)

    if n < k_nn + 10:
        return 0.0  # insufficient data

    xy_past = np.hstack([x_past, y_past])  # (n, k_emb + l_emb)

    mi_joint  = ksg_mi(xy_past, y_future, k_nn=k_nn)
    mi_target = ksg_mi(y_past,  y_future, k_nn=k_nn)

    return max(float(mi_joint - mi_target), 0.0)


def net_te(x: np.ndarray, y: np.ndarray,
           lag: int = 1, k_emb: int = 1, l_emb: int = 1,
           k_nn: int = 5) -> dict:
    """
    Compute TE(X→Y), TE(Y→X), and net flow TE(X→Y) − TE(Y→X).

    Returns dict with keys: te_xy, te_yx, net_flow.
    Positive net_flow means X→Y dominates.
    """
    te_xy = transfer_entropy(x, y, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)
    te_yx = transfer_entropy(y, x, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)
    return {"te_xy": te_xy, "te_yx": te_yx, "net_flow": te_xy - te_yx}


# ── Rolling TE ────────────────────────────────────────────────────────────────
def rolling_te_pair(x: np.ndarray, y: np.ndarray,
                    window: int = 252, step: int = 5,
                    lag: int = 1, k_emb: int = 1, l_emb: int = 1,
                    k_nn: int = 5,
                    standardise: bool = True,
                    verbose: bool = True) -> dict:
    """
    Rolling transfer entropy over a sliding window.

    Parameters
    ----------
    x, y        : aligned 1-D arrays
    window      : rolling window length (default 252 trading days)
    step        : window step size in days (default 5 → weekly update)
    standardise : z-score x and y within each window before computing TE
                  (makes TE values comparable across regimes)

    Returns dict:
      indices   – integer positions of the window end-points
      te_xy     – TE(X→Y) at each position
      te_yx     – TE(Y→X) at each position
      net_flow  – TE(X→Y) - TE(Y→X)
    """
    N = len(x)
    starts = range(0, N - window, step)
    n_windows = len(list(starts))

    te_xy_list, te_yx_list, idx_list = [], [], []

    if verbose:
        from tqdm import tqdm
        iterator = tqdm(range(0, N - window, step), desc="Rolling TE", ncols=80)
    else:
        iterator = range(0, N - window, step)

    for start in iterator:
        end = start + window
        xw = x[start:end].copy()
        yw = y[start:end].copy()

        if standardise:
            xw = (xw - xw.mean()) / (xw.std() + 1e-12)
            yw = (yw - yw.mean()) / (yw.std() + 1e-12)

        te_f = transfer_entropy(xw, yw, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)
        te_b = transfer_entropy(yw, xw, lag=lag, k_emb=k_emb, l_emb=l_emb, k_nn=k_nn)

        te_xy_list.append(te_f)
        te_yx_list.append(te_b)
        idx_list.append(end - 1)  # assign to last day of window

    return {
        "indices":  np.array(idx_list),
        "te_xy":    np.array(te_xy_list),
        "te_yx":    np.array(te_yx_list),
        "net_flow": np.array(te_xy_list) - np.array(te_yx_list),
    }
