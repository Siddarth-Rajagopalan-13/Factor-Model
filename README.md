# Microstructure-Augmented Factor Model for Indian Equities (NSE)

A research implementation of a **Fama–French / Carhart-style equity factor model** augmented with a **microstructure liquidity factor** (Amihud illiquidity), estimated on the **Nifty 500** universe using daily NSE end-of-day Bhavcopy data.

This repository provides the data pipeline, vectorized factor construction, dollar-neutral portfolio sorts, and Fama–MacBeth inference suitable for academic-style backtests of Size (SMB), Value (HML), Momentum (WML), and Illiquidity (ILLIQ) premia in the Indian market.

---

## Overview

Standard asset-pricing models explain cross-sectional variation in equity returns with systematic factors such as market excess return, size, value, and momentum. In emerging and microstructure-sensitive markets such as India, **liquidity risk** is an economically first-order channel: many Nifty 500 names trade with intermittent depth, and price impact can be material relative to quoted spreads.

This project replicates the classical characteristic-based factors and adds an **Amihud (2002) illiquidity** factor constructed from daily absolute returns and rupee trading volume. The resulting specification is a microstructure-augmented linear factor model:

$$
R_{i,t} - R_{f,t}
=
\gamma_{0,t}
+ \gamma_{1,t}\,SMB_{i,t}
+ \gamma_{2,t}\,HML_{i,t}
+ \gamma_{3,t}\,WML_{i,t}
+ \gamma_{4,t}\,ILLIQ_{i,t}
+ \varepsilon_{i,t}
$$

where $R_{f,t}$ is an **India-local** risk-free rate (RBI 91-Day Treasury Bill yield or MIBOR), never a US rate such as Fed Funds or SOFR.

Factor portfolios are formed via quintile/decile sorts and evaluated as **dollar-neutral long–short** strategies. Premia are estimated with **Fama–MacBeth two-pass regressions** using **Newey–West** heteroskedasticity- and autocorrelation-consistent standard errors. Performance reporting includes annualized Sharpe ratios ($\sqrt{252}$ scaling), maximum drawdown, and turnover.

---

## Empirical Results

The current processed sample covers **2 January 2020–31 December 2025**. Statistical inference uses daily observations and Newey–West standard errors with seven lags.

| Factor | Annualized mean | Sharpe | NW $t$-stat | Full-sample conclusion |
|--------|----------------:|-------:|------------:|------------------------|
| **SMB** | 7.95% | 1.54 | 3.19 | Positive size premium |
| **HML** | 7.68% | 0.99 | 2.16 | Positive value premium |
| **WML** | −3.14% | −0.42 | −0.92 | 12–1 momentum unsupported |
| **ILLIQ** | 8.35% | 1.46 | 2.99 | Positive gross illiquidity return |
| **MKT** | 24.84% | 1.29 | 2.65 | Positive equal-weight market return |

The characteristic Fama–MacBeth regression finds significant premia for:

- illiquidity: $t=3.21$;
- size (`log_me_z`): $t=-3.91$, consistent with a small-cap premium; and
- book-to-market: $t=2.40$.

The 12–1 momentum characteristic is indistinguishable from zero ($t=0.01$). In the classical two-pass beta-pricing model, MKT, WML, and SMB betas are priced, while HML and ILLIQ betas are not significant.

The leading qualification is that **SMB and ILLIQ daily returns correlate at 0.77**. The illiquidity result may therefore contain a substantial size exposure. In addition, all factor and backtest returns are gross of realistic trading costs. The evidence supports a size/value result and a promising but not yet independently identified liquidity extension; it does not support the implemented 12–1 momentum sleeve.

See [`notebooks/04_fm_regression_results.ipynb`](notebooks/04_fm_regression_results.ipynb) for the official, reproducible results narrative and [`data/processed/reports/MASTER_REPORT.md`](data/processed/reports/MASTER_REPORT.md) for the generated Phase-5 tearsheet.

---

## Mathematical Formulation

### Amihud Illiquidity

For stock $i$ on trading day $t$, the daily Amihud illiquidity ratio is:

$$
ILLIQ_{i,t}
=
\frac{\lvert R_{i,t}\rvert}{\mathrm{Volume}_{i,t}^{\mathrm{(INR)}}}
$$

where $R_{i,t}$ is the split-/bonus-adjusted daily return and $\mathrm{Volume}_{i,t}^{\mathrm{(INR)}}$ is total traded value in Indian rupees. Days with zero volume are assigned $ILLIQ_{i,t} = \mathrm{NaN}$ (implementation may alternatively use $0$); division by zero is never permitted.

The tradable characteristic is a $D=30$ day rolling average, **lagged by one day** to prevent lookahead:

$$
\overline{ILLIQ}_{i,t}
=
\frac{1}{D}
\sum_{d=t-D+1}^{t}
ILLIQ_{i,d},
\qquad
\mathrm{Signal}_{i,t}^{\mathrm{trade}}
=
\overline{ILLIQ}_{i,t-1}.
$$

Cross-sectional signals are winsorized at the 1st and 99th percentiles (or 3 MADs) before z-scoring or regression.

### Classical Factors (Replication Targets)

| Factor | Characteristic | Long–Short Construction |
|--------|----------------|-------------------------|
| **SMB** | Market capitalization | Small minus Big |
| **HML** | Book-to-market | High minus Low |
| **WML** | Prior 12–1 month return | Winners minus Losers |
| **ILLIQ** | 30-day Amihud | Illiquid minus Liquid (direction tested empirically) |

Monthly rebalances use fundamentals lagged by at least 1–3 months to reflect reporting delays.

### Core OLS / Fama–MacBeth Equation

**Pass 1 (optional time-series betas)** and **Pass 2 (cross-sectional premia)** culminate in period-$t$ cross-sectional OLS:

$$
R_{i,t}^{e}
=
\gamma_{0,t}
+ \boldsymbol{\gamma}_{t}^{\top}
\mathbf{f}_{i,t}
+ \varepsilon_{i,t},
\qquad
R_{i,t}^{e} \equiv R_{i,t} - R_{f,t},
\quad
\mathbf{f}_{i,t}
=
\bigl(SMB_{i,t},\, HML_{i,t},\, WML_{i,t},\, ILLIQ_{i,t}\bigr)^{\top}.
$$

Reported factor premia are time-series means $\hat{\lambda}_{k} = \overline{\gamma}_{k,t}$ with Newey–West standard errors and $t$-statistics.

---

## Data Pipeline Architecture (Indian Market)

```
NSE Bhavcopy (Old cm*.zip | UDiFF PR*.zip)
        │
        ▼
┌───────────────────┐     ┌────────────────────┐
│  data/raw/        │     │ Fundamentals +     │
│  immutable zips   │     │ Nifty 500 PIT      │
└─────────┬─────────┘     └──────────┬─────────┘
          │                          │
          ▼                          ▼
   Polars parsers              Lagged join keys
   series ∈ {EQ, BE}           (1–3 month lag)
          │                          │
          └────────────┬─────────────┘
                       ▼
              DuckDB + Parquet store
           data/processed/** (snappy)
                       │
                       ▼
         Adjusted returns − R_f (RBI / MIBOR)
                       │
                       ▼
         Factors → Sorts → L/S Backtest → FM
```

**Design principles:**

1. **Dual Bhavcopy support** — Old format (`cm<DD><MMM><YYYY>bhav.csv.zip`) and New Unified UDiFF (`PR<DD><MM><YY>.zip`) are normalized to one canonical schema.
2. **Series hygiene** — Retain only `EQ` and `BE`; exclude `BZ`, debt, and rights issues.
3. **Corporate actions** — Returns use split- and bonus-adjusted closes only.
4. **Survivorship** — Delisted or suspended names are retained; post-event returns are marked `NaN` (liquidation), not silently dropped.
5. **Symbol discipline** — Append `.NS` for `yfinance`; strip exchange suffixes when matching raw NSE CSVs.
6. **Engine choice** — Prefer **DuckDB** / **Polars** over raw Pandas for multi-year joins; persist intermediates as **snappy Parquet**, partitioned by `year` or `symbol`.

Detailed phase-by-phase engineering steps live in [`PLAN.md`](PLAN.md).

---

## Repository Layout

```
├── data/
│   ├── raw/                 # Source Bhavcopy archives (gitignored content)
│   └── processed/           # Canonical Parquet / DuckDB artifacts
├── src/
│   ├── data/                # Ingestion, cleaning, store
│   ├── factors/             # SMB, HML, WML, Amihud
│   └── backtest/            # Sorts, portfolios, FM, metrics
├── tests/                   # pytest (Amihud edge cases, dollar neutrality, …)
├── notebooks/               # EDA, diagnostics, tearsheets
├── PLAN.md                  # Implementation roadmap (Phases 1–5)
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites

- Python **3.11+**
- macOS / Linux recommended

### Install

```bash
git clone <repo-url> Factor-Model
cd Factor-Model

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -U pip
pip install -r requirements.txt
```

### Verify

```bash
pytest -q
```

### Reproduce the results

Run the phase scripts in order after downloading the required inputs:

```bash
python scripts/download_all_inputs.py
python scripts/run_phase2.py
python scripts/run_phase3.py
python scripts/run_phase4.py
python scripts/run_phase5.py

jupyter lab notebooks/04_fm_regression_results.ipynb
```

Phase 5 writes the frozen tables and charts under `data/processed/reports/`. The official notebook reads those artifacts rather than silently refitting models, so its displayed results remain traceable to the pipeline run.

Useful outputs:

- `data/processed/reports/MASTER_REPORT.md` — consolidated research tearsheet;
- `data/processed/reports/phase5_factor_metrics.parquet` — factor performance and inference;
- `data/processed/reports/fama_macbeth_lambdas.parquet` — characteristic premia;
- `data/processed/reports/two_pass_fm_lambdas.parquet` — beta risk prices; and
- `notebooks/04_fm_regression_results.ipynb` — official interpretation and figures.

---

## Testing Contracts

Per project performance standards, unit tests must verify at minimum:

1. Zero-volume days yield `NaN` (or `0`) for Amihud ILLIQ — never `ZeroDivisionError`.
2. Long–short portfolio weights sum to `0.0` (dollar neutral).
3. Long-sleeve weights are strictly positive; short-sleeve weights are strictly negative.

---

## References (conceptual)

- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds.
- Carhart, M. M. (1997). On persistence in mutual fund performance.
- Amihud, Y. (2002). Illiquidity and stock returns: Cross-section and time-series effects.
- Fama, E. F., & MacBeth, J. D. (1973). Risk, return, and equilibrium: Empirical tests.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix.

---

## License & Disclaimer

Research / educational use. Not investment advice. NSE data redistribution may be subject to exchange terms; keep proprietary market data under `data/raw/` and out of public commits.
