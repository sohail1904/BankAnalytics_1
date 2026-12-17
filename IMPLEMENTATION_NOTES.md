# BankAnalytics — six-bank upgrade implementation notes

## Implemented

1. Expanded the deterministic public demonstration data from two to six bank OHLCV series plus the synthetic Nifty benchmark.
2. Updated the bank selector and market-data upload/Yahoo adapter to support Dhanlaxmi Bank, City Union Bank, Bank of Maharashtra, South Indian Bank, Karur Vysya Bank and Karnataka Bank.
3. Added `sixbank_pages.py`, which independently trains Logistic Regression, Decision Tree and Random Forest models for each bank.
4. Added six-bank held-out ROC curves, AUC comparisons, confusion matrices, accuracy, precision, recall, specificity, F1 and feature-importance views.
5. Used chronological 60% train / 20% validation / 20% test partitions with a one-observation purge; probability cutoffs are selected on validation data, not the test set.
6. Added six-bank long-only portfolio construction methods: equal weight, minimum variance, maximum Sharpe and maximum historical return.
7. Added six-bank efficient opportunity-set sampling, correlation matrix, covariance-based risk contributions, historical VaR/CVaR, drawdown, deterministic stress scenarios and 10,000-path empirical Monte Carlo simulation.
8. Added monthly, quarterly and annual inverse-volatility rebalancing demonstrations.
9. Extended the Algorithmic Trading and Advanced Algorithmic Trading Lab to all six banks.
10. Added green buy-entry and red sell-exit markers to the ATR trading price chart, with fill-price tooltips, and signal-transition markers to the original strategy price chart.
11. Updated the PDF research-report generator to use the six-bank ML metrics.
12. Updated deployment instructions, market-data upload requirements and public synthetic-data disclosures.

## Validation performed in the build environment

- Generated 1,550 business-session synthetic OHLCV observations for each of the six banks.
- Confirmed the generated daily price and common-return files contain all six banks plus Nifty.
- Trained 18 models (three model families × six banks) and generated held-out predictions and ROC data in a local validation run.
- Confirmed each bank has three model-evaluation rows and the portfolio optimizer produces long-only weights summing to 100%.
- Ran an ATR backtest for a newly added bank and confirmed that it generated entry/exit trades with fill prices and exit reasons.
- Python syntax compilation passed for the updated Streamlit modules.

## Important result interpretation

Some model AUC values are close to or below 0.50. This is intentionally shown rather than hidden: the public demo data is synthetic and the models are educational demonstrations, not evidence of predictive or trading skill. The dashboard should be explained as a course-methodology implementation.

## Limitations and items to verify after deployment

- Streamlit is not installed in the file-build runtime, so a live browser rendering and Streamlit Cloud rebuild were not executed here.
- Yahoo Finance is still disabled by default because the owner has not obtained public-display/redistribution permission.
- Uploaded CSV data must include all six bank codes and NIFTY. Session uploads are held in memory; they are not saved.
- Some specialist legacy econometric/Markov/GARCH/stability pages retain the original two-bank fitted research sample. The expanded six-bank deliverables are the main machine-learning, portfolio/risk, stock-performance and algorithmic-trading modules.
- Annual fundamentals are supplied group research inputs; confirm provenance, definitions, units and redistribution rights.
