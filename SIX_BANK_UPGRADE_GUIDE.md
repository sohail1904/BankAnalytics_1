# Six-bank implementation — faculty / viva explanation

## Coverage

The expanded application covers Dhanlaxmi Bank, City Union Bank, Bank of Maharashtra, South Indian Bank, Karur Vysya Bank and Karnataka Bank. The public release creates synthetic daily OHLCV series for each bank and a synthetic Nifty 50 proxy. It is explicitly labelled as demonstration data, not real market history.

## Machine learning and evaluation

For each bank, the app independently trains:
- Logistic Regression — estimates the probability of a positive next-session return using a logistic function.
- Decision Tree — creates understandable if/then splits in the technical and market features.
- Random Forest — combines 250 decision trees and averages their predicted probabilities to reduce dependence on one tree.

Features include 1-day, 5-day and 20-day returns, 20-day volatility, moving-average gap, RSI, MACD relative to price, volume ratio, and Nifty returns.

The target is whether the following session's return is positive. Predictors are measured at the current session close, and the label is the next session's return. The data is split chronologically into 60% training, 20% validation and 20% final testing, with a one-observation gap between partitions. The probability threshold is selected on validation data using Youden's J statistic. Final test data is not used to select the threshold.

The dashboard reports ROC curves and AUC, accuracy, precision, recall/sensitivity, specificity, F1 and confusion matrices. AUC near 0.50 indicates weak ranking ability. It is academically appropriate to report weak or below-baseline results honestly rather than claim that a model is accurate when it is not.

## Portfolio and risk

The portfolio module uses common daily returns across all six banks. It calculates four long-only portfolios:
- Equal weight — each bank receives one-sixth of the allocation.
- Minimum variance — minimizes estimated portfolio variance.
- Maximum Sharpe — maximizes estimated excess return per unit of volatility.
- Maximum return — maximizes historical arithmetic return subject to long-only fully invested constraints.

It also displays a sampled six-bank efficient opportunity set, correlation matrix, covariance-based risk contributions, historical daily VaR and CVaR, maximum drawdown, deterministic single-bank and broad-market stress scenarios, and 10,000 empirical Monte Carlo paths. Monthly, quarterly and annual inverse-volatility rebalancing is also included.

## Algorithmic trading: entry and exit markers

The ATR backtest uses signals known at a completed session close and models entries at the next session's open proxy. Green upward triangles identify simulated buy entries; red downward triangles identify simulated sell exits. Dashed lines show active ATR stop-loss and take-profit levels. The trade ledger records entry date, exit date, fill prices, quantity, exit reason, charges and net P&L.

If a bar crosses both stop and target, the simulator assumes the stop was hit first. These are educational historical simulations, not live orders or guaranteed fills.

## Data and limitations

All daily prices and daily-derived outputs in the public release are synthetic. They are generated to demonstrate the workflow and must not be described as actual NSE performance. The six-bank annual fundamental table is a separate supplied group research input whose source, definitions, units and redistribution rights should be verified. Yahoo Finance fetching remains disabled until appropriate written permission for automated access and public display/redistribution is obtained.

## Synthetic baseline test AUC snapshot

The following values are the held-out test AUCs from the included synthetic public demonstration sample. They are provided for transparency and should not be interpreted as actual bank forecasting performance:

| Bank | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Bank of Maharashtra | 0.475 | 0.487 | 0.483 |
| City Union Bank | 0.462 | 0.475 | 0.458 |
| Dhanlaxmi Bank | 0.525 | 0.511 | 0.531 |
| Karnataka Bank | 0.452 | 0.471 | 0.500 |
| Karur Vysya Bank | 0.497 | 0.502 | 0.528 |
| South Indian Bank | 0.440 | 0.488 | 0.499 |

Several values are close to 0.50 or below it. This is a useful viva point: the project demonstrates correct model implementation and evaluation, but the results do not support claiming reliable predictive power. Model quality must be assessed on real, authorized, out-of-sample data before any practical use.
