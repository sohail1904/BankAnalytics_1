# BankAnalytics — consolidated six-bank repair package

This package is based on the latest six-bank release files available in the project workspace.

## Repairs and checks

- Goal Programming now accepts a target annual return, maximum annual volatility, minimum allocation and maximum allocation per bank.
- It optimizes a long-only, fully invested six-bank allocation against the requested return/risk goals and explicitly reports unmet goals when targets are infeasible.
- Machine Learning & Evaluation trains Logistic Regression, Decision Tree and Random Forest separately for each of the six banks using chronological train/validation/test partitions; the app computes ROC/AUC and classification diagnostics from the selected bank's OHLCV data.
- Portfolio and risk modules use the six common daily return series for all six banks.
- Included offline structural check validates Python syntax and confirms the six required bank series plus NIFTY are present.

## Important interpretation

The included public-demo daily market series are synthetic demonstration data, not actual exchange prices. Model AUC values can be near 0.50 or lower; this is a result to interpret, not proof that the code failed. A model can execute correctly while having weak predictive power.

## Deploy using GitHub website

1. Download and extract this ZIP locally.
2. Open the existing GitHub repository and choose **Add file → Upload files**.
3. Upload the extracted contents, preserving the folder structure. Do not upload the ZIP as a single file.
4. Allow replacement of files with matching names and commit to the branch Streamlit deploys from.
5. In Streamlit Community Cloud, confirm the app's main file is `app.py`, then reboot the app.
6. Run `VERIFY_RELEASE.py` locally if you have Python installed.

Do not delete supporting modules, `data/`, or `figures/`. Keep `.streamlit/secrets.toml` and credentials out of GitHub.

## If the deployed app still errors

Open Streamlit **Manage app → Logs** and capture the first traceback line that points to a project file (not the generic wrapper message). A deployment ZIP cannot correct a repository/branch mismatch, wrong Streamlit main-file path, or an unrelated runtime environment error without the exact log.
