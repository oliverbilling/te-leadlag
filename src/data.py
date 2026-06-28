"""
Data pipeline for Cross-Asset Lead-Lag TE project.
Fetches sector ETFs (yfinance), FRED credit spreads, and VIX.
Computes stationary transforms and validates stationarity.
"""
import os
import pickle
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred
from dotenv import load_dotenv
from statsmodels.tsa.stattools import adfuller, kpss

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROC.mkdir(parents=True, exist_ok=True)

# ── constants ─────────────────────────────────────────────────────────────────
SECTOR_ETFS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLB"]
SECTOR_NAMES = {
    "XLF": "Financials", "XLE": "Energy", "XLK": "Technology",
    "XLV": "Health Care", "XLI": "Industrials", "XLB": "Materials",
}
CREDIT_SERIES = {
    "BAA10Y": "Moody's Baa Spread",
    "AAA10Y": "Moody's Aaa Spread",
}
# Human-readable names including derived series
CREDIT_NAMES = {
    "QUALITY_SPREAD": "Baa-Aaa Quality Spread",
    "BAA10Y": "Moody's Baa Spread",
    "AAA10Y": "Moody's Aaa Spread",
}
VIX_TICKER = "^VIX"
START_DATE = "2006-01-01"


# ── FRED client ───────────────────────────────────────────────────────────────
def get_fred_client():
    load_dotenv()
    api_key = os.getenv("FRED_API_KEY")
    if not api_key or api_key == "your_fred_api_key_here":
        raise ValueError(
            "FRED_API_KEY not set.\n"
            "  1. Copy .env.example → .env\n"
            "  2. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html\n"
            "  3. Paste the key into .env"
        )
    return Fred(api_key=api_key)


# ── fetch helpers ──────────────────────────────────────────────────────────────
def fetch_equity(tickers=None, start=START_DATE, end=None, cache=True):
    tickers = tickers or (SECTOR_ETFS + [VIX_TICKER])
    end = end or date.today().isoformat()
    cache_path = DATA_RAW / f"equity_{start}_{end}.pkl"

    if cache and cache_path.exists():
        print(f"  [cache] equity from {cache_path.name}")
        return pickle.load(open(cache_path, "rb"))

    print(f"  Fetching {tickers} via yfinance  {start} → {end}")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

    # Verify actual ranges
    valid = prices.dropna(how="all")
    print(f"  Returned: {valid.shape[0]} rows × {valid.shape[1]} cols")
    for col in valid.columns:
        s = valid[col].dropna()
        if len(s):
            print(f"    {col}: {len(s)} obs  {s.index[0].date()} → {s.index[-1].date()}")

    if cache:
        pickle.dump(prices, open(cache_path, "wb"))
    return prices


def fetch_credit(series_ids=None, start=START_DATE, end=None, cache=True):
    series_ids = series_ids or list(CREDIT_SERIES.keys())
    end = end or date.today().isoformat()
    tag = "_".join(series_ids)
    cache_path = DATA_RAW / f"credit_{tag}_{start}_{end}.pkl"

    if cache and cache_path.exists():
        print(f"  [cache] credit from {cache_path.name}")
        return pickle.load(open(cache_path, "rb"))

    fred = get_fred_client()
    dfs = {}
    for sid in series_ids:
        print(f"  Fetching FRED {sid}  {start} → {end}")
        s = fred.get_series(sid, observation_start=start, observation_end=end)
        s = s.dropna()
        actual_start = s.index[0].date() if len(s) else "N/A"
        actual_end   = s.index[-1].date() if len(s) else "N/A"
        print(f"    {sid}: {len(s)} obs  {actual_start} → {actual_end}")
        if len(s) < 100:
            print(f"    ⚠ WARNING: only {len(s)} observations — FRED key may be restricted")
        dfs[sid] = s

    df = pd.DataFrame(dfs)
    df.index = pd.to_datetime(df.index)

    if cache:
        pickle.dump(df, open(cache_path, "wb"))
    return df


# ── stationarity tests ────────────────────────────────────────────────────────
def stationarity_test(series: pd.Series, name: str, verbose=True) -> dict:
    """ADF (H₀: unit root) + KPSS (H₀: stationary). Both must agree for 'stationary'."""
    clean = series.dropna()
    if len(clean) < 20:
        return {"stationary": None, "note": "insufficient data"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, _, _, _, _ = adfuller(clean, autolag="AIC")
        kpss_stat, kpss_p, _, _ = kpss(clean, regression="c", nlags="auto")

    adf_reject  = adf_p < 0.05   # reject unit root → stationary signal
    kpss_ok     = kpss_p > 0.05  # fail to reject stationarity
    stationary  = adf_reject and kpss_ok
    mixed       = adf_reject != kpss_ok

    if verbose:
        a = "✓" if adf_reject else "✗"
        k = "✓" if kpss_ok else "✗"
        verdict = "STATIONARY" if stationary else ("MIXED" if mixed else "NON-STAT")
        print(f"  {name:42s}  ADF p={adf_p:.3f}{a}  KPSS p={kpss_p:.3f}{k}  → {verdict}")

    return {
        "adf_stat": adf_stat, "adf_p": adf_p, "adf_reject_unit_root": adf_reject,
        "kpss_stat": kpss_stat, "kpss_p": kpss_p, "kpss_fail_reject": kpss_ok,
        "stationary": stationary, "mixed": mixed,
    }


# ── main pipeline ──────────────────────────────────────────────────────────────
def build_dataset(start=START_DATE, end=None, cache=True, verbose=True):
    """
    Full data pipeline. Returns:
      daily         – aligned daily DataFrame of stationary series + VIX level
      weekly        – weekly-resampled version (sum for returns/changes; mean for VIX)
      equity_prices – raw prices
      credit_levels – raw FRED levels
      vix_level     – VIX daily levels
      stationarity  – ADF/KPSS results per series
    """
    end = end or date.today().isoformat()
    if verbose:
        print("=" * 65)
        print("PHASE 2: DATA PIPELINE")
        print("=" * 65)

    # 1. Fetch -----------------------------------------------------------------
    if verbose: print("\n[1] Fetching raw data …")
    equity_raw  = fetch_equity(start=start, end=end, cache=cache)
    credit_raw  = fetch_credit(start=start, end=end, cache=cache)

    equity_prices = equity_raw[[t for t in SECTOR_ETFS if t in equity_raw.columns]].copy()
    vix_raw       = equity_raw[VIX_TICKER].copy() if VIX_TICKER in equity_raw.columns else None

    # 2. Stationary transforms ------------------------------------------------
    if verbose: print("\n[2] Computing stationary transforms …")

    # Equity: log returns  r_t = ln(P_t / P_{t-1})
    equity_ret = np.log(equity_prices / equity_prices.shift(1)).dropna(how="all")

    # Credit: first-differences of the SPREAD LEVEL on FRED calendar days
    # Strategy: ffill levels to equity trading days, then diff.
    # This way Δspread on Monday = level[Monday] - level[last_available_Friday].
    equity_idx = equity_ret.index
    credit_aligned = credit_raw.reindex(equity_idx, method="ffill", limit=3)
    credit_changes = credit_aligned.diff().dropna(how="all")

    # Derived quality spread = Δ(BAA10Y - AAA10Y): strips out common rate moves,
    # isolates pure credit risk premium — more sensitive to stress than BAA10Y alone.
    if "BAA10Y" in credit_changes.columns and "AAA10Y" in credit_changes.columns:
        qs = credit_changes["BAA10Y"] - credit_changes["AAA10Y"]
        credit_changes.insert(0, "QUALITY_SPREAD", qs)

    # VIX aligned
    vix_aligned = vix_raw.reindex(equity_idx, method="ffill", limit=3) if vix_raw is not None else None

    # 3. Align to common trading-day index ------------------------------------
    if verbose: print("\n[3] Aligning to common trading-day index …")
    daily = pd.concat(
        [equity_ret, credit_changes] + ([vix_aligned.rename("VIX")] if vix_aligned is not None else []),
        axis=1
    ).dropna(how="any")

    if verbose:
        print(f"  Combined daily: {daily.shape[0]} rows × {daily.shape[1]} cols")
        print(f"  Date range: {daily.index[0].date()} → {daily.index[-1].date()}")
        print(f"  Columns: {daily.columns.tolist()}")

    # Weekly: sum returns/changes (correct for additive series), mean VIX
    non_vix  = [c for c in daily.columns if c != "VIX"]
    weekly_nv = daily[non_vix].resample("W").sum()
    weekly_vix = daily["VIX"].resample("W").mean() if "VIX" in daily.columns else None
    weekly = pd.concat(
        [weekly_nv] + ([weekly_vix] if weekly_vix is not None else []), axis=1
    ).dropna(how="any")
    if verbose:
        print(f"  Weekly: {weekly.shape[0]} rows × {weekly.shape[1]} cols  "
              f"{weekly.index[0].date()} → {weekly.index[-1].date()}")

    # 4. Stationarity tests ---------------------------------------------------
    if verbose:
        print("\n[4] Stationarity tests (all non-VIX series should be stationary):")
        print("-" * 75)

    stat_results = {}
    for col in daily.columns:
        if col == "VIX":
            continue  # VIX level is non-stationary; used as a regime variable only
        stat_results[col] = stationarity_test(daily[col], col, verbose=verbose)

    if verbose:
        # VIX level note
        if vix_aligned is not None:
            r = adfuller(daily["VIX"].dropna(), autolag="AIC")
            print(f"\n  VIX level: ADF p={r[1]:.3f} "
                  f"({'stat' if r[1] < 0.05 else 'NON-STAT – expected, used as regime var only'})")

        n_ok  = sum(v.get("stationary", False) for v in stat_results.values())
        n_mix = sum(v.get("mixed", False) for v in stat_results.values())
        print(f"\n  {n_ok}/{len(stat_results)} fully stationary, {n_mix} mixed.")
        if n_ok + n_mix < len(stat_results):
            bad = [k for k, v in stat_results.items() if not v.get("stationary") and not v.get("mixed")]
            print(f"  ⚠ Non-stationary: {bad}")

    return {
        "daily": daily,
        "weekly": weekly,
        "equity_prices": equity_prices,
        "credit_levels": credit_raw,
        "vix_level": vix_aligned,
        "stationarity": stat_results,
        "equity_tickers": [c for c in daily.columns if c in SECTOR_ETFS],
        "credit_tickers": [c for c in daily.columns if c not in SECTOR_ETFS and c != "VIX"],
    }


# ── convenience ───────────────────────────────────────────────────────────────
def load_cached_dataset():
    """Load dataset from disk if available, else re-build."""
    proc = DATA_PROC / "dataset.pkl"
    if proc.exists():
        print("[cache] Loading processed dataset …")
        return pickle.load(open(proc, "rb"))
    ds = build_dataset()
    pickle.dump(ds, open(proc, "wb"))
    return ds
