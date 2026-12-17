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
print("PASS: Python syntax, six-bank OHLCV, daily prices, common returns and NIFTY benchmark.")
