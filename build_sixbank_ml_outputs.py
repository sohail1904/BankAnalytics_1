"""Build audit CSV snapshots for six-bank Logistic, Decision Tree and Random Forest evaluation."""
from pathlib import Path
import pandas as pd
from sixbank_pages import _train_all_models

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ohlcv = pd.read_csv(DATA / "ohlcv.csv")
prices = pd.read_csv(DATA / "daily_prices.csv")
metrics, roc, importance, predictions = _train_all_models(ohlcv, prices)
metrics.to_csv(DATA / "six_bank_ml_metrics.csv", index=False)
roc.to_csv(DATA / "six_bank_ml_roc.csv", index=False)
importance.to_csv(DATA / "six_bank_ml_importance.csv", index=False)
predictions.to_csv(DATA / "six_bank_ml_predictions.csv", index=False)
print(f"Saved {len(metrics)} model rows across {metrics.Bank.nunique()} banks.")
