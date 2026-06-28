"""
Signal construction and backtesting for the TE-gated credit-lead-equity strategy.

Signal design principle:
  TE measures DIRECTION OF INFORMATION FLOW, not direction of the trade.
  A valid signal needs BOTH:
    (a) TE gate – is credit currently informative about equity? (rolling TE percentile)
    (b) Direction – which way is credit moving? (spread widening = bearish equity)

  position = sign(−credit_spread_change_MA) × TE_gate_activation
"""
import numpy as np
import pandas as pd


# ── Signal construction ────────────────────────────────────────────────────────
def build_signal(rolling_te: np.ndarray,
                 te_dates: pd.DatetimeIndex,
                 credit_changes: pd.Series,
                 te_threshold_pct: float = 0.60,
                 direction_window: int = 20,
                 smoothing_window: int = 15) -> pd.Series:
    """
    Construct the TE-gated directional signal.

    Parameters
    ----------
    rolling_te        : array of rolling TE(credit→equity) values
    te_dates          : DatetimeIndex corresponding to rolling_te
    credit_changes    : daily credit spread changes (same index as main data)
    te_threshold_pct  : activate gate when rolling TE > this percentile of recent history
    direction_window  : days over which to smooth the credit direction signal
    smoothing_window  : days over which to smooth the final raw signal

    Returns
    -------
    signal : pd.Series of smoothed positions in [−1, 1], indexed by date.
             Lagged by 1 day (signal known at close t−1, trades at close t).
    """
    # --- TE gate: percentile rank within rolling 252-day window ---------------
    te_series = pd.Series(rolling_te, index=te_dates)

    # Expand onto full daily index (forward-fill between TE update steps)
    full_index = credit_changes.index
    te_daily = te_series.reindex(full_index, method="ffill")

    # Rolling percentile rank: fraction of last 252 TE values that are ≤ current TE
    def pct_rank(s, window=252):
        def rank_last(x):
            if len(x) < 10:
                return np.nan
            return np.mean(x[:-1] <= x[-1])
        return s.rolling(window, min_periods=20).apply(rank_last, raw=True)

    te_pct = pct_rank(te_daily)
    te_gate = (te_pct >= te_threshold_pct).astype(float)

    # --- Credit direction: sign of smoothed spread change ---------------------
    # Positive credit change = spreads WIDENING = bearish equity → short signal
    credit_dir = credit_changes.rolling(direction_window, min_periods=1).mean()
    # sign(−credit_dir): widening → negative credit_dir → positive (long) signal? No:
    # widening = spread_change > 0 → credit_dir > 0 → we expect equity DOWN → SHORT
    # sign(−credit_dir): if credit_dir > 0 → signal = −1 (short equity) ✓
    direction  = -np.sign(credit_dir)

    # --- Raw signal = direction × gate ----------------------------------------
    raw_signal = direction * te_gate

    # --- Smooth to reduce turnover -------------------------------------------
    smoothed = raw_signal.rolling(smoothing_window, min_periods=1).mean()

    # --- Lag by 1 day (signal known at t−1, applied to return at t) -----------
    signal = smoothed.shift(1)

    return signal


# ── Backtest ───────────────────────────────────────────────────────────────────
def backtest(signal: pd.Series,
             equity_returns: pd.Series,
             tc_bps: float = 10.0,
             label: str = "strategy") -> dict:
    """
    Vectorised backtest with transaction costs.

    Parameters
    ----------
    signal         : position series in [−1, 1], lagged so no look-ahead
    equity_returns : log returns of the equity series
    tc_bps         : one-way transaction cost in basis points

    Returns dict with full performance metrics and time series.
    """
    tc = tc_bps / 10_000.0

    # Align
    both    = pd.concat([signal, equity_returns], axis=1).dropna()
    pos     = both.iloc[:, 0]
    ret     = both.iloc[:, 1]

    # Gross PnL = position × return
    gross_pnl = pos * ret

    # Transaction costs = |Δposition| × tc
    delta_pos = pos.diff().abs().fillna(0.0)
    tc_pnl    = delta_pos * tc

    net_pnl   = gross_pnl - tc_pnl

    # Cumulative returns
    cum_gross = (1 + gross_pnl).cumprod()
    cum_net   = (1 + net_pnl).cumprod()

    # Metrics
    n_years = len(ret) / 252.0

    def sharpe(r):
        mu  = r.mean() * 252
        sig = r.std()  * np.sqrt(252)
        return mu / sig if sig > 0 else np.nan

    def cagr(c):
        if len(c) == 0 or c.iloc[0] == 0:
            return np.nan
        return (c.iloc[-1] / c.iloc[0]) ** (1 / n_years) - 1

    def max_drawdown(c):
        roll_max = c.cummax()
        dd = (c - roll_max) / roll_max
        return float(dd.min())

    def annualised_turnover(d):
        return d.sum() / n_years

    hit_rate = float(np.mean(gross_pnl > 0))

    metrics = {
        "label":            label,
        "sharpe_gross":     sharpe(gross_pnl),
        "sharpe_net":       sharpe(net_pnl),
        "cagr_gross":       cagr(cum_gross),
        "cagr_net":         cagr(cum_net),
        "max_dd":           max_drawdown(cum_net),
        "hit_rate":         hit_rate,
        "turnover_annual":  annualised_turnover(delta_pos),
        "tc_as_pct_gross":  tc_pnl.sum() / (gross_pnl[gross_pnl > 0].sum() + 1e-9),
        "n_obs":            len(ret),
        "n_years":          n_years,
    }
    series = {
        "gross_pnl": gross_pnl,
        "net_pnl":   net_pnl,
        "cum_gross": cum_gross,
        "cum_net":   cum_net,
        "position":  pos,
        "tc_pnl":    tc_pnl,
    }
    return {**metrics, "series": series}


# ── Naive benchmark ────────────────────────────────────────────────────────────
def build_naive_signal(credit_changes: pd.Series,
                        direction_window: int = 20,
                        smoothing_window: int = 15) -> pd.Series:
    """
    Baseline: trade on credit direction alone, no TE filter.
    Used to isolate the value-add of the TE gate.
    """
    credit_dir = credit_changes.rolling(direction_window, min_periods=1).mean()
    direction  = -np.sign(credit_dir)
    smoothed   = direction.rolling(smoothing_window, min_periods=1).mean()
    return smoothed.shift(1)


# ── Parameter grid search ─────────────────────────────────────────────────────
def parameter_grid(rolling_te: np.ndarray,
                   te_dates: pd.DatetimeIndex,
                   credit_changes: pd.Series,
                   equity_returns: pd.Series,
                   tc_bps: float = 10.0,
                   thresholds: list = None,
                   smoothing_windows: list = None,
                   direction_window: int = 20) -> pd.DataFrame:
    """
    Grid search over te_threshold_pct and smoothing_window.
    Returns DataFrame of results sorted by net Sharpe.
    """
    thresholds       = thresholds       or [0.40, 0.50, 0.60, 0.70, 0.80]
    smoothing_windows = smoothing_windows or [5, 10, 15, 20, 30]

    rows = []
    for thresh in thresholds:
        for sw in smoothing_windows:
            sig = build_signal(
                rolling_te, te_dates, credit_changes,
                te_threshold_pct=thresh,
                direction_window=direction_window,
                smoothing_window=sw,
            )
            res = backtest(sig, equity_returns, tc_bps=tc_bps,
                           label=f"thresh={thresh:.2f}_sw={sw}")
            rows.append({
                "threshold":      thresh,
                "smooth_window":  sw,
                "sharpe_net":     res["sharpe_net"],
                "sharpe_gross":   res["sharpe_gross"],
                "cagr_net":       res["cagr_net"],
                "max_dd":         res["max_dd"],
                "turnover":       res["turnover_annual"],
                "tc_pct_gross":   res["tc_as_pct_gross"],
            })

    df = pd.DataFrame(rows).sort_values("sharpe_net", ascending=False)
    return df
