# Cross-Asset Lead-Lag Analysis via Transfer Entropy

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-orange)
![SciPy](https://img.shields.io/badge/SciPy-1.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-10%2F10%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

## TL;DR

This project tests whether changes in the Moody's Baa-Aaa corporate credit quality spread (FRED: BAA10Y minus AAA10Y) contain directional information about future sector equity returns — measured via transfer entropy (TE) rather than correlation or Granger causality. The static, full-sample result rejects the naive hypothesis: equity price-discovers faster than credit across all six US sector ETFs over 2006–2026. However, VIX-regime conditioning reveals statistically significant heterogeneity in five of six sectors (p < 0.01), with the quality spread leading equity most strongly during low-volatility periods. A TE-gated trading signal achieves a net Sharpe ratio of 0.23–0.26 on XLF after 10 bps one-way costs, though calendar-block analysis shows performance is uneven across periods — this fragility is documented honestly.

---

## Why Transfer Entropy?

The relationship between credit spreads and equity returns is plausibly nonlinear. Standard approaches have limitations for this kind of question:

- **Correlation** — symmetric by construction; cannot distinguish whether X causes Y or Y causes X
- **Granger causality** — tests only linear (first-moment) predictability; misspecified if the true dependence is nonlinear

Transfer entropy (Schreiber, 2000), estimated here via the KSG k-nearest-neighbour method (Kraskov et al., 2004), is:

- **Asymmetric**: TE(X→Y) ≠ TE(Y→X) in general — direction of information flow is explicit
- **Nonlinear**: captures any probabilistic dependence, not just linear correlation
- **Model-free**: no distributional assumptions, no lag-order specification

**Concrete validation — this is why TE rather than Granger here:**

On synthetic data where Y_t = X_{t-1}² + noise (X ~ Uniform(-1, 1)):

| Method | Result |
|--------|--------|
| Granger causality p-value (X→Y) | 0.16 — **fails to detect** |
| TE(X→Y) vs TE(Y→X) | 5.3× higher — **correctly identifies coupling** |

Because X is symmetric uniform, E[X³] = 0, so Cov(X, X²) = 0 exactly. Granger's linear regression finds nothing. TE, being model-free, detects the nonlinear dependence. This test — built into the `tests/` suite — is the methodological justification for using TE on potentially nonlinear financial data.

---

## Key Results

### 1. Estimator Validation (synthetic ground truth)

![Estimator validation](results/figures/estimator_validation.png)

All 10 synthetic validation tests pass. Independence: TE ≈ 0 ✓. Linear coupling: TE(X→Y) >> TE(Y→X), Granger also detects ✓. Nonlinear coupling: TE detects, Granger fails ✓. k-NN stability and sample-size convergence confirmed ✓.

---

### 2. Static TE — Full-Sample Result (hypothesis rejected)

![Static TE](results/figures/static_te_barchart.png)

Over the full 2006–2026 sample (N = 5,148 daily observations), TE(equity→credit) > TE(credit→equity) for all six sectors, regardless of which credit series is used (BAA10Y, AAA10Y, or quality spread). Zero sectors are significant for the credit→equity direction after Benjamini-Hochberg FDR correction.

**This rejects the hypothesis that credit leads equity unconditionally.** In liquid markets with continuous price discovery, equity reprices faster than the over-the-counter credit market.

---

### 3. Regime-Conditional TE — Where the Signal Lives

![Regime analysis](results/figures/regime_analysis.png)

Splitting daily observations by VIX tercile (Low ≤ 14.9, Mid ≤ 20.3, High > 20.3) reveals statistically significant regime heterogeneity in 5 of 6 sectors:

| Sector | Low-VIX net TE | Mid-VIX net TE | High-VIX net TE | p-value |
|--------|--------------|--------------|--------------|---------|
| XLF (Financials) | +0.026 | +0.002 | +0.027 | 0.75 (ns) |
| XLE (Energy) | +0.013 | +0.000 | **+0.020** | 0.005 |
| XLK (Technology) | +0.009 | −0.012 | +0.003 | 0.005 |
| XLV (Health Care) | **+0.025** | −0.010 | +0.012 | < 0.001 |
| XLI (Industrials) | **+0.018** | −0.010 | +0.006 | < 0.001 |
| XLB (Materials) | **+0.029** | −0.003 | +0.015 | < 0.001 |

Positive values = credit leads equity. The pattern is **not** the simple "credit leads more in stress" story — only XLE matches that narrative. For the other four significant sectors, the quality spread leads equity most strongly in calm (low-VIX) markets, weakens in mid-VIX, and partially recovers in high-VIX. The mid-VIX regime is consistently the noisiest.

---

### 4. Rolling TE Dynamics

![Rolling TE heatmap](results/figures/rolling_te_heatmap.png)

On 252-day rolling windows (step = 5 days), credit leads equity (positive net TE) in 61–74% of windows with the quality spread, compared to 52–55% with the aggregate BAA10Y spread. The quality spread — which isolates the within-IG credit risk premium by netting out common rate movements — is materially more informative than the aggregate level.

---

### 5. Trading Signal Performance

Signal design: `position = sign(−credit_MA) × TE_gate`, where the TE gate activates when rolling TE percentile rank exceeds a threshold. Smoothed over 15 days to control turnover (~6–8× annualised). One-day execution lag throughout.

**Full-sample results (threshold = 0.60, smooth = 15d, 10 bps one-way TC):**

| Sector | Sharpe (net) | CAGR (net) | Max DD | TE value-add vs naive |
|--------|------------|----------|--------|----------------------|
| XLF | +0.230 | +1.97% | −35.2% | +0.170 |
| XLK | +0.148 | +1.04% | −32.3% | +0.016 |
| XLV | +0.207 | +1.45% | −29.9% | +0.129 |
| XLI | +0.035 | −0.12% | −37.1% | −0.079 |
| XLB | +0.083 | +0.20% | −42.7% | −0.059 |
| XLE | −0.046 | −1.45% | −49.5% | −0.073 |

Best optimised (XLF, threshold = 0.80, smooth = 15d): net Sharpe **0.264**. Neighbouring parameters stable (neighbour std = 0.034).

![Backtest Sharpe comparison](results/figures/backtest_sharpe_comparison.png)

---

### 6. Calendar-Block Robustness

![Calendar blocks](results/figures/calendar_block_sharpe.png)

**XLF ~4-year calendar blocks:**

| Period | Net Sharpe | Note |
|--------|----------|------|
| 2006–2009 | +0.450 | GFC — quality spread very informative |
| 2010–2013 | −0.550 | EU debt crisis — signal negative |
| 2014–2017 | +0.836 | Strongest block |
| 2018–2021 | +0.408 | COVID dislocation |
| 2022–now | +0.181 | Rate hike cycle |

4/5 blocks positive → **Reasonably Robust** (vs. 2/5 with the aggregate BAA10Y spread). The 2010–2013 block is the persistent failure: during the European debt crisis, quality spread dynamics were driven more by sovereign/systemic contagion than by corporate credit fundamentals, reducing its predictive value for US equity sectors.

---

## Limitations

**The static finding rejects the headline hypothesis.** Equity leads credit unconditionally. The trading signal only works because it conditions on regime (via VIX) and on the TE being elevated — it is not a simple "credit-leads-equity" strategy.

**Calendar-block fragility.** 2010–2013 is clearly negative for both best sectors tested. A systematic strategy that cannot survive an entire 4-year period is not robust in any practical sense.

**Aggregate credit data.** The Baa-Aaa quality spread is an investment-grade aggregate. Sector-specific CDS (bank CDS for XLF, energy company CDS for XLE) would be a cleaner test. The aggregate dilutes the sector-specific signal. High-yield OAS (BAMLH0A0HYM2) would be preferable but FRED's free API restricts it to ~3 years of history.

**Regime pattern is more nuanced than expected.** The credit-leads-equity relationship is strongest in *calm* (low-VIX) markets for most sectors — the opposite of a simple "flight-to-quality leads equity" story. Only the Energy sector shows the credit-leads-more-in-stress pattern.

**No transaction cost modelling beyond flat bps.** Bid-ask spread, market impact, and short-selling costs for sector ETFs at this turnover (6–8× annualised) are not modelled.

---

## Methodology

### Transfer Entropy Estimator (KSG)

TE(X→Y) = I([X_past, Y_past]; Y_future) − I(Y_past; Y_future), measured in nats. Estimated using the Kraskov-Stögbauer-Grassberger (KSG) k-nearest-neighbour estimator: for each point, find its k-th nearest neighbour in joint space under the Chebyshev (L∞) norm using `scipy.cKDTree`; then count marginal neighbours within the same radius; MI ≈ ψ(k) − ⟨ψ(nₓ+1) + ψ(n_y+1)⟩ + ψ(N). Implemented entirely from scratch in `src/estimators.py` — no black-box MI libraries. Validated on 10 synthetic tests before application to real data.

### Bootstrap Significance Testing

Null distributions are constructed using the Politis-Romano stationary block bootstrap: resample the *source* series (preserving its autocorrelation structure) while keeping the *target* fixed, thus destroying directional dependence under H₀. Block lengths are geometrically distributed (mean ≈ √N). 99 bootstrap replicates per sector/direction. Multiple testing correction uses Benjamini-Hochberg FDR (α = 5%). Implemented in `src/bootstrap.py`.

### Signal Construction and Backtest

Rolling TE (252-day window, 5-day step) is computed for each sector. The signal activates when the rolling TE percentile rank exceeds a threshold (0.60–0.80), and the credit quality spread is trending in a direction consistent with equity movement. A 15–30 day rolling mean smooths the signal to control turnover. One-day execution lag prevents look-ahead. Transaction costs: 10 bps one-way, applied as |Δposition| × TC daily. Implemented in `src/signal.py`.

---

## Repository Structure

```
.
├── src/                        # Core Python package
│   ├── estimators.py           # KSG mutual information and transfer entropy
│   ├── bootstrap.py            # Politis-Romano stationary block bootstrap
│   ├── signal.py               # Signal construction, backtest, parameter grid
│   └── data.py                 # FRED + yfinance pipeline, stationarity checks
│
├── scripts/                    # Reproducible analysis pipeline (run in order)
│   ├── 01_data_pipeline.py     # Fetch data, compute transforms, stationarity tests
│   ├── 02_validate_estimator.py# Synthetic validation suite (must pass before real data)
│   ├── 03_static_te.py         # Full-sample TE + bootstrap significance
│   ├── 04_rolling_te.py        # Rolling 252-day TE across all sectors
│   ├── 05_regime_analysis.py   # VIX-tercile regime conditioning
│   ├── 06_backtest.py          # Signal construction and backtest
│   └── 07_robustness.py        # Lag decay, sub-period, calendar blocks
│
├── tests/
│   └── test_estimator.py       # Pytest suite — 10 synthetic validation tests
│
├── notebooks/
│   └── te_demonstration.ipynb  # Self-contained TE concept demonstration
│
├── results/
│   ├── figures/                # All output figures (PNG)
│   └── tables/                 # All output tables (CSV)
│
├── data/                       # Not committed — regenerated by scripts/
│   ├── raw/                    # Downloaded FRED + yfinance data (pkl cache)
│   └── processed/              # Computed TE results (pkl cache)
│
├── .env.example                # API key template — copy to .env and fill in
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

### Data Flow

```
FRED API  ──► BAA10Y, AAA10Y (Moody's Baa/Aaa spreads, 2006–2026)  ─┐
yfinance  ──► XLF, XLE, XLK, XLV, XLI, XLB close prices            ├─► src/data.py
                                                                      │   stationarity (ADF + KPSS)
                                                                      │   QUALITY_SPREAD = Δ(BAA10Y − AAA10Y)
                                                                      ▼
                                          KSG estimator (src/estimators.py)
                                          validated on synthetic data first
                                                      │
                              ┌───────────────────────┴───────────────────────┐
                              ▼                                               ▼
                    Static TE                                       Rolling TE (252d)
                    + bootstrap significance                         + regime analysis
                    (scripts/03, 04)                                 (scripts/04, 05)
                              │                                               │
                              └───────────────────────┬───────────────────────┘
                                                      ▼
                                          Signal construction + backtest
                                          (scripts/06)
                                                      │
                                                      ▼
                                          Robustness checks
                                          lag decay, sub-period, calendar blocks
                                          (scripts/07)
```

---

## Reproducing Results

### Setup

```bash
git clone https://github.com/YOUR_USERNAME/te-leadlag.git
cd te-leadlag

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### API Keys

A free FRED API key is required for credit spread data. Register at [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html).

```bash
cp .env.example .env
# edit .env and add: FRED_API_KEY=your_key_here
```

### Data sources

| Series | Source | Description |
|--------|--------|-------------|
| `BAA10Y` | FRED | Moody's Baa corporate spread over 10yr Treasury |
| `AAA10Y` | FRED | Moody's Aaa corporate spread over 10yr Treasury |
| `QUALITY_SPREAD` | Derived | BAA10Y − AAA10Y (within-IG credit risk premium) |
| XLF, XLE, XLK, XLV, XLI, XLB | yfinance | US sector ETF daily close prices |

### Run the tests

```bash
python -m pytest tests/ -v
```

All 10 tests should pass in ~5 seconds.

### Run the full pipeline

```bash
python scripts/01_data_pipeline.py
python scripts/02_validate_estimator.py   # must pass before proceeding
python scripts/03_static_te.py
python scripts/04_rolling_te.py           # ~4 minutes (rolling KD-tree)
python scripts/05_regime_analysis.py
python scripts/06_backtest.py
python scripts/07_robustness.py
```

Results are written to `results/figures/` (PNG) and `results/tables/` (CSV). The scripts cache intermediate computations in `data/processed/` so they can be re-run cheaply.

---

## References

- Schreiber, T. (2000). Measuring information transfer. *Physical Review Letters*, 85(2), 461.
- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E*, 69(6), 066138.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society*, 57(1), 289–300.
