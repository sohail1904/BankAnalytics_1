# BankAnalytics — final repair and deployment notes

## Repairs in this package

1. **Markov Chain:** no longer assumes that saved transition tables exist for every selected bank. For banks without legacy precomputed outputs, it derives Bear / Sideways / Bull states and the transition matrix directly from that bank's daily price series. Empty matrices are handled safely.
2. **Combined Trading & Mean Reversion:** no longer depends on a two-bank legacy strategy file. It calculates moving averages, MACD, RSI, volume averages, mean-reversion signals, return summaries, and entry/exit markers from the selected bank's OHLCV series for all six banks. Empty post-2024 samples and unpopulated indicators are handled.
3. **Machine Learning modules:** modules now have distinct purposes rather than changing only the heading. Logistic Regression diagnostics focus on Logistic Regression; Decision Tree & Explainable AI focuses on the Decision Tree and includes a shallow training-sample tree diagram; Ensemble & Walk-forward Validation shows cross-model comparison; Model Calibration & Monitoring adds a held-out probability calibration view and Brier score. The main Machine Learning & Evaluation page remains the overall six-bank comparison.
4. **Entropy & CHAID:** routed to its dedicated classroom analysis instead of the generic six-bank model page. The saved entropy / CHAID artefacts are from the original Dhanlaxmi and City Union sample only; other banks receive an explicit scope notice rather than a blank page or a misleading result.
5. **Six-bank coverage:** the included daily data supports all six banks. The training routine was executed against the included OHLCV and Nifty series and returned 18 results: Logistic Regression, Decision Tree and Random Forest for each of six banks.
6. **Release validation:** `VERIFY_RELEASE.py` now checks syntax, all six market-data series, all six-bank model rows, three classifiers per bank, ROC data, and the presence of the repaired page logic.

## Deployment

- Extract this ZIP locally.
- Upload the **contents** of the extracted folder to the GitHub repository root, preserving `data/`, `figures/`, and `.streamlit/` folder structure. Replace files with matching names.
- Ensure `app.py` is in the repository root and Streamlit Community Cloud points to `app.py` on the correct branch.
- Keep `requirements.txt` and all data / source modules. Do not upload `.streamlit/secrets.toml` or credentials.
- Reboot the Streamlit app after the GitHub commit is complete.

## Data and model limitations

The bundled daily price series are synthetic public-demo data, not actual NSE/Yahoo market quotations. The six-bank models execute independently using chronological 60% train / 20% validation / 20% test partitions with a one-observation purge. Model AUC can be close to 0.50 or lower; that is model performance, not necessarily an execution error. Entropy / CHAID classroom artefacts and some older econometric pages remain limited to their original two-bank fitted sample and are labelled accordingly.
