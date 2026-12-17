# BankAnalytics | Group 6 — Six-Bank Public Demonstration Release

A Streamlit financial-analytics research dashboard for the NMIMS Financial Analytics project. The public release includes six-bank daily synthetic market data, six-bank portfolio and risk analytics, independently trained machine-learning models for each bank, and a multi-bank algorithmic-trading lab.

## Important public-data notice

**The public release uses synthetic daily market data for all six banks and a synthetic Nifty 50 proxy.** The daily stock prices, OHLCV bars, index series, returns, technical indicators, trading signals, backtests, machine-learning predictions, portfolio estimates and market-risk outputs are generated deterministically for software demonstration. They are not actual NSE observations, are not Yahoo Finance downloads and must not be used for investment decisions.

The six-bank annual fundamental comparison remains based on the supplied group research dataset. Its source provenance, accounting definitions, monetary units and redistribution rights should be checked against the original filings/workbook before public reliance.

No actual raw Yahoo/NSE market prices are redistributed in this package. The owner confirmed that no public-display/redistribution licence is currently available. Accordingly, Yahoo Finance fetching is disabled by default.

## Six-bank coverage

| Bank | Internal code | Yahoo Finance symbol (gated) |
|---|---|---|
| Dhanlaxmi Bank | `DHANBANK` | `DHANBANK.NS` |
| City Union Bank | `CUB` | `CUB.NS` |
| Bank of Maharashtra | `MAHABANK` | `MAHABANK.NS` |
| South Indian Bank | `SOUTHBANK` | `SOUTHBANK.NS` |
| Karur Vysya Bank | `KARURVYSYA` | `KARURVYSYA.NS` |
| Karnataka Bank | `KTKBANK` | `KTKBANK.NS` |

## Features

- Executive Investment Dashboard and six-bank annual fundamentals
- Six-bank synthetic daily stock performance and market comparison
- Six-bank long-only portfolio optimization: equal weight, minimum variance, maximum Sharpe and maximum-return portfolios
- Six-bank efficient opportunity set, return correlation, portfolio risk contribution and diversification analysis
- Historical VaR, CVaR, maximum drawdown, bank-specific stress scenarios and 10,000-path empirical Monte Carlo simulation
- Monthly, quarterly and annual six-bank dynamic rebalancing demonstration
- Six-bank supervised machine learning: Logistic Regression, Decision Tree and Random Forest independently fitted for every bank
- Six-bank held-out ROC curves, AUC, confusion matrices, accuracy, precision, recall, specificity, F1 and feature importance
- Chronological train/validation/test separation; probability thresholds selected on validation data
- CAPM and market attribution, event-study demonstration and data-quality checks
- Six-bank runtime entropy/Gini tree comparison and CHAID-style chi-square screening; six-bank distributed-lag regression; six-bank investment decision support\n- Original econometrics, Markov chain, GARCH, and explainable AI research modules
- Algorithmic Trading and Advanced Algorithmic Trading Lab for all six banks
- Entry and exit markers on historical strategy price charts, trade-by-trade ledger, ATR stops, take-profit, trailing stops, dynamic position sizing, transaction-cost/slippage analysis, parameter optimization, market-regime robustness and signal monitoring
- PDF research report generator and CSV downloads

No fraud or credit-risk scope is included.

## Repository layout

`app.py` is the Streamlit entry point. Supporting Python modules and the `data/` and `figures/` directories are required. Do not upload only `app.py`.

```text
app.py
requirements.txt
market_data.py
models.py
extra_pages.py
advanced_pages.py
course_pages.py
enhancement_pages.py
sixbank_pages.py
build_sixbank_ml_outputs.py
algo_trading_engine.py
algo_trading_pages.py
upgrade_models.py
course_models.py
advanced.py
data/
figures/
.streamlit/secrets.toml.example
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Extract the release ZIP.
2. Upload the **contents** of the extracted folder to the root of the existing GitHub repository, preserving the directory structure.
3. Keep the full `data/` and `figures/` folders and every Python helper module.
4. Do not commit a real `.streamlit/secrets.toml`, API key or other credential.
5. Keep the Streamlit main file path set to `app.py`.
6. Commit to `main` and allow Streamlit to rebuild the existing app.
7. Verify the public banner says that all six daily market series are synthetic demonstration data.

The existing Streamlit app URL and GitHub repository can remain unchanged. Do not delete the supporting files or upload only the ZIP as a single repository file.

## Market data options

### Public default: synthetic demo

The public app starts with deterministic synthetic OHLCV for all six banks and a synthetic Nifty proxy. The same six-bank data powers the public ML, portfolio, risk and algorithmic-trading demonstration pages.

### Session-only authorized CSV upload

Visitors may upload their own authorized OHLCV CSV for the current session. The file is processed in memory and is not written to the repository. The CSV must contain:

`Date,Bank,Open,High,Low,Close,Volume`

Include rows for all six bank codes listed above and `NIFTY`. The Nifty row must also contain OHLCV values because the upload adapter uses the same schema for each series. Use `market_data_upload_template.csv` as the header template.

The upload updates session market prices, six-bank return series, OHLCV trading inputs, and the six-bank machine-learning models are retrained on the uploaded data when the ML page is opened. Portfolio and risk metrics are recalculated from uploaded daily returns. Upload data is not persisted to disk.

### Yahoo Finance connector — disabled by default

The code includes a gated `yfinance` connector for the six bank symbols and Nifty. It will not fetch Yahoo data unless the app owner configures an explicit permission flag after obtaining written permission that covers automated access and public display/redistribution. Public visibility of a web page or ticker does not itself establish redistribution rights. `yfinance` is an unofficial client and not an official Yahoo Finance API.

Only after rights have been confirmed, add this to Streamlit Cloud app Secrets (not GitHub):

```toml
[market_data]
yahoo_public_display_licensed = true
```

Do not set this flag without the relevant permission.

## Rebuild synthetic research inputs

From the project root:

```bash
python generate_demo_market_data.py
python build_sixbank_ml_outputs.py
```

This regenerates the six-bank daily prices, OHLCV, signal series, simple strategy comparison and annual market comparison. The six-bank machine-learning page trains its Logistic Regression, Decision Tree and Random Forest models from the current daily OHLCV and benchmark data at runtime. Baseline audit snapshots are included as `data/six_bank_ml_metrics.csv`, `data/six_bank_ml_roc.csv`, `data/six_bank_ml_importance.csv` and `data/six_bank_ml_predictions.csv`. Do not replace synthetic data with real vendor/exchange data in a public deployment without checking the applicable rights.

## Methodology and limitations

- All daily prices in this public build are synthetic. The simulated returns and model metrics are for demonstrating analytical workflows, not for evaluating actual bank securities.
- Each bank's supervised models use features observable at the signal close and a target based on the next session's return. The data is divided chronologically into training, validation and held-out test segments; the operating probability threshold is selected on validation data.
- ROC-AUC measures ranking discrimination, not profitability. AUC near 0.50 is weak. Random Forest or any other model may perform poorly; the dashboard displays results without hiding weak metrics.
- The six-bank portfolio is long-only, fully invested and based on historical sample means/covariance. The efficient opportunity set is Monte Carlo sampled, not an exact continuous frontier. Outputs are in-sample estimates and sensitive to assumptions.
- Monte Carlo paths resample historical portfolio returns independently; they do not model serial dependence, changing market regimes or tail events beyond those in the sample.
- Risk contribution is covariance-based. VaR and CVaR are historical estimates, not maximum-loss limits.
- The ATR trading lab is an educational historical simulation. Entry and exit markers indicate modelled fills; they are not live orders or guaranteed execution prices. Same-bar stop/target ambiguity is handled conservatively.
- Some specialist legacy econometric, Markov and advanced stability pages retain the original two-bank fitted research sample. Entropy/CHAID, distributed-lag and investment decision pages now calculate from the selected bank or all six banks at runtime. The six-bank ML, portfolio/risk, stock-performance and trading modules are the expanded all-six-bank components.
- Annual fundamentals remain supplied group research inputs; verify source provenance, accounting definitions, units and redistribution rights.
- No live order routing, investment recommendations or guaranteed execution is provided.
