"""Offline structural checks for the BankAnalytics six-bank release."""
from pathlib import Path
import pandas as pd
import py_compile

ROOT = Path(__file__).resolve().parent
BANKS = {"DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK"}

for source in ROOT.rglob("*.py"):
    py_compile.compile(str(source), doraise=True)

ohlcv = pd.read_csv(ROOT / "data" / "ohlcv.csv")
prices = pd.read_csv(ROOT / "data" / "daily_prices.csv")
returns = pd.read_csv(ROOT / "data" / "common_returns.csv")
assert BANKS.issubset(set(ohlcv["Bank"].dropna().unique())), "OHLCV is missing one or more banks"
assert BANKS.issubset(set(prices.columns)), "Daily prices is missing one or more banks"
assert BANKS.issubset(set(returns.columns)), "Common returns is missing one or more banks"
assert "NIFTY" in prices.columns and "NIFTY" in returns.columns, "NIFTY benchmark is missing"
assert all(c in ohlcv.columns for c in ["Date", "Bank", "Open", "High", "Low", "Close", "Volume"])
assert len(ohlcv) >= 6 * 150, "Insufficient OHLCV rows"
assert len(returns) >= 150, "Insufficient common-return rows"
metrics = pd.read_csv(ROOT / "data" / "six_bank_ml_metrics.csv")
assert set(metrics["Bank"].unique()) == BANKS, "Six-bank ML metrics do not cover all six banks"
assert metrics.groupby("Bank")["Model"].nunique().eq(3).all(), "Each bank must have three evaluated classifiers"
assert {"FPR", "TPR", "Bank", "Model"}.issubset(pd.read_csv(ROOT / "data" / "six_bank_ml_roc.csv").columns), "Six-bank ROC data is incomplete"
assert "Markov chain" in (ROOT / "extra_pages.py").read_text(), "Markov repair missing"
assert "Combined trading & mean reversion" in (ROOT / "extra_pages.py").read_text(), "Combined trading repair missing"
assert "Model Calibration & Monitoring" in (ROOT / "sixbank_pages.py").read_text(), "ML module differentiation missing"
print("PASS: syntax, six-bank OHLCV/prices/returns, three ML models per bank, ROC data and repaired page routing.")
