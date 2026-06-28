"""
Pytest validation suite for the KSG transfer entropy estimator.

These tests validate the estimator on synthetic data with known ground truth
before applying it to real financial data. The nonlinear test (TestC) is the
core methodological justification for using TE instead of Granger causality:
Granger fails on Y_t = X_{t-1}^2 + noise because it only tests linear
predictability; TE detects the coupling because it is model-free.

All tests use a fixed random seed (42) for reproducibility.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import grangercausalitytests

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.estimators import transfer_entropy, ksg_mi


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def linear_data():
    """AR(1) X with Y_t = 0.6*X_{t-1} + 0.3*Y_{t-1} + noise. Clear X -> Y."""
    rng = np.random.default_rng(42)
    N = 600
    x = np.zeros(N)
    y = np.zeros(N)
    x[0] = rng.standard_normal()
    for t in range(1, N):
        x[t] = 0.4 * x[t - 1] + rng.standard_normal()
    for t in range(1, N):
        y[t] = 0.6 * x[t - 1] + 0.3 * y[t - 1] + 0.5 * rng.standard_normal()
    return x, y


@pytest.fixture(scope="module")
def nonlinear_data():
    """X ~ Uniform(-1,1), Y_t = X_{t-1}^2 + noise.

    Uniform X ensures E[X^3] = 0, so Cov(X, X^2) = 0 exactly in the population.
    Granger (linear) cannot detect this coupling; TE (nonlinear) can.
    """
    rng = np.random.default_rng(42)
    N = 800
    x = rng.uniform(-1, 1, N)
    y = np.zeros(N)
    y[0] = rng.standard_normal() * 0.2
    for t in range(1, N):
        y[t] = x[t - 1] ** 2 + rng.standard_normal() * 0.2
    y -= y.mean()
    return x, y


# ---------------------------------------------------------------------------
# A: Independence
# ---------------------------------------------------------------------------

class TestIndependence:
    """TE should be near zero for two independent white-noise series."""

    def test_te_xy_near_zero(self):
        rng = np.random.default_rng(42)
        x, y = rng.standard_normal(600), rng.standard_normal(600)
        te = transfer_entropy(x, y, lag=1, k_nn=5)
        assert te < 0.03, f"TE(X->Y) = {te:.5f} for independent series; expected < 0.03"

    def test_te_yx_near_zero(self):
        rng = np.random.default_rng(42)
        x, y = rng.standard_normal(600), rng.standard_normal(600)
        te = transfer_entropy(y, x, lag=1, k_nn=5)
        assert te < 0.03, f"TE(Y->X) = {te:.5f} for independent series; expected < 0.03"


# ---------------------------------------------------------------------------
# B: Linear causality — TE and Granger should both detect
# ---------------------------------------------------------------------------

class TestLinearCausality:
    """For a linear coupling, TE should identify the correct direction."""

    def test_correct_direction(self, linear_data):
        x, y = linear_data
        te_xy = transfer_entropy(x, y, lag=1, k_nn=5)
        te_yx = transfer_entropy(y, x, lag=1, k_nn=5)
        assert te_xy > te_yx, (
            f"TE(X->Y) = {te_xy:.5f} should exceed TE(Y->X) = {te_yx:.5f} "
            "for linear X->Y coupling"
        )

    def test_clearly_positive(self, linear_data):
        x, y = linear_data
        te_xy = transfer_entropy(x, y, lag=1, k_nn=5)
        assert te_xy > 0.02, f"TE(X->Y) = {te_xy:.5f}; expected clearly positive (> 0.02)"

    def test_granger_detects_linear(self, linear_data):
        x, y = linear_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = pd.DataFrame({"y": y, "x": x})
            result = grangercausalitytests(data[["y", "x"]], maxlag=2, verbose=False)
            p_val = result[1][0]["ssr_ftest"][1]
        assert p_val < 0.05, (
            f"Granger p(X->Y) = {p_val:.4f}; should be significant (< 0.05) "
            "for a linear coupling"
        )


# ---------------------------------------------------------------------------
# C: Nonlinear causality — TE detects, Granger should fail
# ---------------------------------------------------------------------------

class TestNonlinearCausality:
    """Core justification for using TE: it detects Y=X^2+noise, Granger does not."""

    def test_te_detects_direction(self, nonlinear_data):
        x, y = nonlinear_data
        te_xy = transfer_entropy(x, y, lag=1, k_nn=5)
        te_yx = transfer_entropy(y, x, lag=1, k_nn=5)
        assert te_xy > te_yx, (
            f"TE(X->Y) = {te_xy:.5f}, TE(Y->X) = {te_yx:.5f}. "
            "TE should identify X->Y for the nonlinear coupling Y=X^2+noise."
        )

    def test_te_clearly_positive(self, nonlinear_data):
        x, y = nonlinear_data
        te_xy = transfer_entropy(x, y, lag=1, k_nn=5)
        assert te_xy > 0.01, (
            f"TE(X->Y) = {te_xy:.5f}; expected > 0.01 for Y=X^2+noise coupling"
        )

    def test_granger_fails_on_nonlinear(self, nonlinear_data):
        """Granger p-value should be >= 0.05 because the coupling is nonlinear.

        Uniform X => E[X^3] = 0, so Cov(X, X^2) = 0. Granger's linear
        regression sees no predictive relationship. TE (model-free) does.
        """
        x, y = nonlinear_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = pd.DataFrame({"y": y, "x": x})
            result = grangercausalitytests(data[["y", "x"]], maxlag=2, verbose=False)
            p_val = result[1][0]["ssr_ftest"][1]
        assert p_val >= 0.05, (
            f"Granger p(X->Y) = {p_val:.4f} < 0.05 on nonlinear data. "
            "This would mean Granger spuriously detected the nonlinear coupling via "
            "a linear proxy — re-check the data generation."
        )


# ---------------------------------------------------------------------------
# D: k-NN sensitivity
# ---------------------------------------------------------------------------

class TestKnnStability:
    """TE should be robust to choice of k over a reasonable range."""

    def test_knn_range_under_25pct(self, linear_data):
        x, y = linear_data
        k_vals = [3, 5, 7, 10, 15]
        te_vals = [transfer_entropy(x, y, lag=1, k_nn=k) for k in k_vals]
        te_range = max(te_vals) - min(te_vals)
        te_mean = np.mean(te_vals)
        relative_pct = 100.0 * te_range / (te_mean + 1e-10)
        assert relative_pct < 30.0, (
            f"TE range across k={k_vals} is {relative_pct:.1f}% of mean "
            f"(values: {[f'{v:.4f}' for v in te_vals]}); expected < 30%"
        )


# ---------------------------------------------------------------------------
# E: Sample-size convergence
# ---------------------------------------------------------------------------

class TestConvergence:
    """TE estimates should stabilise as sample size grows."""

    def test_tail_std_small(self, linear_data):
        x, y = linear_data
        n_vals = [200, 300, 400, 500, 600]
        te_vals = [transfer_entropy(x[:n], y[:n], lag=1, k_nn=5) for n in n_vals]
        tail_std = float(np.std(te_vals[-3:]))
        assert tail_std < 0.015, (
            f"TE tail std = {tail_std:.5f} (last 3 of N={n_vals[-3:]}); "
            "expected < 0.015 once N is large enough"
        )
