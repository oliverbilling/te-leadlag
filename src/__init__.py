"""
te_leadlag — Transfer entropy lead-lag analysis for credit and equity markets.

Public API
----------
estimators : KSG mutual information and transfer entropy (from scratch)
bootstrap  : Politis-Romano stationary block bootstrap for significance testing
signal     : TE-gated directional signal construction and vectorised backtest
data       : FRED + yfinance data pipeline with stationarity checks
"""
from src.estimators import ksg_mi, transfer_entropy, net_te, rolling_te_pair
from src.bootstrap import (
    stationary_block_bootstrap,
    te_null_distribution,
    compute_pvalue,
    benjamini_hochberg,
    run_sector_significance,
)
from src.signal import build_signal, backtest, build_naive_signal, parameter_grid

__all__ = [
    "ksg_mi",
    "transfer_entropy",
    "net_te",
    "rolling_te_pair",
    "stationary_block_bootstrap",
    "te_null_distribution",
    "compute_pvalue",
    "benjamini_hochberg",
    "run_sector_significance",
    "build_signal",
    "backtest",
    "build_naive_signal",
    "parameter_grid",
]
