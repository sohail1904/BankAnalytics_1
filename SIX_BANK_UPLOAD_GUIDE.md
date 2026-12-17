# Authorized six-bank OHLCV upload

The app accepts an in-memory CSV with exactly these required fields:

`Date,Bank,Open,High,Low,Close,Volume`

Include observations for each of the following internal bank codes and for the Nifty benchmark:

- `DHANBANK` — Dhanlaxmi Bank
- `CUB` — City Union Bank
- `MAHABANK` — Bank of Maharashtra
- `SOUTHBANK` — South Indian Bank
- `KARURVYSYA` — Karur Vysya Bank
- `KTKBANK` — Karnataka Bank
- `NIFTY` — Nifty 50 benchmark

Use one row per date per series. Dates should be parseable by pandas; OHLC values must be positive numbers. The app aligns available series by date and does not interpolate missing observations.

The upload is processed in memory for the current app session and is not written to GitHub or the application data folder. Only upload data that you are authorized to use. Do not upload a vendor file if its licence does not permit this use.

The `NIFTY` row uses the same OHLCV schema as each bank. Include benchmark OHLCV so CAPM and market-sensitive model features can be calculated.
