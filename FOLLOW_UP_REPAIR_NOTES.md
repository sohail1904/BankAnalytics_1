# Follow-up repair — 17 December 2026

This release addresses runtime issues visible after deployment of the prior repaired archive.

## Fixes
- `course_chaid_splits.csv` was a newline-only file. The loader now treats empty optional CSV artefacts as empty dataframes instead of raising `pandas.errors.EmptyDataError`.
- The Entropy & CHAID comparison is now calculated at runtime for whichever of the six banks is selected. It fits Gini and entropy decision trees and reports exploratory chi-square feature screens. It no longer relies on the incomplete two-bank classroom artefacts.
- Distributed lag analysis is now calculated for all six banks from the selected bank's daily returns and the Nifty proxy, with a chronological 70/30 split.
- Investment decision engine now calculates a six-bank scorecard and long-only minimum-variance portfolio from the daily price series rather than showing the old two-bank research notice.
- Existing six-bank ML modules remain distinct: Logistic Regression diagnostics, Decision Tree explainability, ensemble/walk-forward comparison, and calibration/monitoring each select different diagnostics while retaining the all-six-bank comparison.

## Important interpretation
The public demo daily prices are synthetic demonstration data. Regression coefficients, tree metrics, portfolio weights and risk statistics are illustrative historical calculations, not actual market evidence or investment advice. The CHAID screen is explicitly labelled as CHAID-style chi-square screening, not a certified commercial CHAID implementation.
