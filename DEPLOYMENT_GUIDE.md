# BankAnalytics — six-bank deployment guide

## Before uploading

- Use the updated `BankAnalytics_SixBank_Final_Release.zip` package.
- Keep the GitHub repository private unless the supplied annual fundamentals and all other group inputs are cleared for redistribution.
- Do not delete supporting modules or the `data/` and `figures/` folders. `app.py` is the entry point, not the whole application.
- Do not add a real `.streamlit/secrets.toml` or API credentials to GitHub.

## Update the existing GitHub repository using the website

1. Download and extract the release ZIP on your computer.
2. Open the existing `Financial-Analytics-Group-6` repository on GitHub.
3. Choose **Add file → Upload files**.
4. Drag the extracted files and folders into the upload area. If GitHub asks to replace files, upload the newer versions. Keep the folder structure.
5. Ensure the root contains `app.py`, `requirements.txt`, `sixbank_pages.py`, `market_data.py` and the other helper modules, plus `data/` and `figures/`.
6. Commit the changes to `main`.
7. Open Streamlit Community Cloud and wait for the existing app to rebuild. Keep its main file path as `app.py`.
8. Verify the left sidebar lets you select all six banks and that the public synthetic-data notice appears.

You do not need to delete the repository or upload the ZIP as a single file. Upload the ZIP's extracted contents.

## Main files required

- `app.py` — Streamlit application entry point
- `sixbank_pages.py` — six-bank machine-learning, portfolio and risk modules
- `market_data.py` — synthetic, session-upload and gated Yahoo data adapters
- `algo_trading_engine.py`, `algo_trading_pages.py` — trading simulation and entry/exit chart markers
- `models.py`, `extra_pages.py`, `advanced_pages.py`, `course_pages.py`, `enhancement_pages.py`
- `requirements.txt` — runtime dependencies
- `data/` — daily synthetic inputs and supplied annual fundamentals
- `figures/` — decision-tree visualizations

## Public data behaviour

Default: synthetic OHLCV and return data for all six banks and a synthetic Nifty proxy. The ML page independently trains Logistic Regression, Decision Tree and Random Forest for each bank. Portfolio and risk calculations use all six daily return series. The algorithmic-trading lab supports all six banks and displays simulated entry/exit points.

Yahoo Finance fetching is disabled because no public-display/redistribution permission has been supplied. A visitor may upload their own authorized six-bank OHLCV CSV for the current session. The upload must include all six bank codes and `NIFTY`; it is not saved to the repository. See `PUBLIC_DATA_NOTICE.md`.

## Optional Yahoo activation after permission

Only after obtaining written permission for automated access and public display/redistribution, configure this in Streamlit Cloud → App settings → Secrets:

```toml
[market_data]
yahoo_public_display_licensed = true
```

Never put this secret file in GitHub. Leave the value false unless the required permission has been obtained.

## Troubleshooting

- If imports fail, confirm that all helper `.py` files were uploaded and that the requirements installation completed.
- If the app fails during startup, inspect Streamlit Cloud logs for the exact missing file or dependency.
- If a page is blank, check the selected bank and whether the data source contains all six banks and the Nifty benchmark.
- For session uploads, required columns are `Date`, `Bank`, `Open`, `High`, `Low`, `Close`, `Volume`; include `DHANBANK`, `CUB`, `MAHABANK`, `SOUTHBANK`, `KARURVYSYA`, `KTKBANK`, and `NIFTY`.
- If Streamlit does not rebuild, open the app's Manage app panel and inspect the deployment logs.
