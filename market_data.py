"""Market-data adapters for BankAnalytics.

The public release defaults to synthetic demonstration data. Actual market data
is only fetched from Yahoo Finance when the app owner has explicitly configured
an authorization flag after obtaining the required public-display/redistribution
rights. Visitors may also upload their own authorized OHLCV CSV for their current
session; uploads are not written to disk.
"""
from __future__ import annotations
from typing import Mapping, Any
import numpy as np
import pandas as pd

BANK_TICKERS = {
    "DHANBANK": "DHANBANK.NS",
    "CUB": "CUB.NS",
    "MAHABANK": "MAHABANK.NS",
    "SOUTHBANK": "SOUTHBANK.NS",
    "KARURVYSYA": "KARURVYSYA.NS",
    "KTKBANK": "KTKBANK.NS",
    "NIFTY": "^NSEI",
}

BANK_CODES = ["DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK"]


def yahoo_public_display_authorized(secrets: Any = None) -> bool:
    """Fail closed. Only an explicit Streamlit secret can enable Yahoo fetching."""
    try:
        section = secrets.get("market_data", {}) if secrets is not None else {}
        return bool(section.get("yahoo_public_display_licensed", False))
    except Exception:
        return False


def fetch_yahoo_ohlcv(period: str = "5y", secrets: Any = None) -> pd.DataFrame:
    """Fetch Yahoo OHLCV only after explicit permission has been configured.

    This uses yfinance, an unofficial client. It is intentionally disabled by
    default and must not be enabled merely because a ticker is publicly viewable.
    """
    if not yahoo_public_display_authorized(secrets):
        raise PermissionError(
            "Yahoo Finance public display is disabled. Obtain written permission "
            "for automated access and public display/redistribution, then set "
            "[market_data] yahoo_public_display_licensed = true in Streamlit Secrets."
        )
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance after authorization to enable this connector.") from exc

    pieces = []
    for bank, ticker in BANK_TICKERS.items():
        frame = yf.download(ticker, period=period, interval="1d", auto_adjust=True,
                            actions=False, progress=False, threads=False)
        if frame is None or frame.empty:
            continue
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame.reset_index()
        date_col = "Date" if "Date" in frame.columns else "Datetime"
        frame = frame.rename(columns={date_col: "Date", "Adj Close": "Close"})
        frame["Bank"] = bank
        needed = ["Date", "Bank", "Open", "High", "Low", "Close", "Volume"]
        if all(c in frame.columns for c in needed):
            pieces.append(frame[needed])
    if not pieces:
        raise RuntimeError("Yahoo Finance returned no usable OHLCV observations.")
    return pd.concat(pieces, ignore_index=True)


def _normalise_bank(value: Any) -> str:
    raw = str(value).strip().upper()
    aliases = {
        "DHANLAXMI BANK": "DHANBANK", "DHANBANK.NS": "DHANBANK", "DHANBANK": "DHANBANK",
        "CITY UNION BANK": "CUB", "CITY UNION": "CUB", "CUB.NS": "CUB", "CUB": "CUB",
        "BANK OF MAHARASHTRA": "MAHABANK", "MAHABANK.NS": "MAHABANK", "MAHABANK": "MAHABANK",
        "SOUTH INDIAN BANK": "SOUTHBANK", "SOUTHBANK.NS": "SOUTHBANK", "SOUTHBANK": "SOUTHBANK",
        "KARUR VYSYA BANK": "KARURVYSYA", "KARURVYSYA.NS": "KARURVYSYA", "KARURVYSYA": "KARURVYSYA",
        "KARNATAKA BANK": "KTKBANK", "KTKBANK.NS": "KTKBANK", "KTKBANK": "KTKBANK",
        "NIFTY 50": "NIFTY", "NIFTY": "NIFTY", "^NSEI": "NIFTY", "NSEI": "NIFTY",
    }
    return aliases.get(raw, raw)


def _signal_frame(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    close = d["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(com=13, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["MA12"] = close.rolling(12).mean()
    d["MA26"] = close.rolling(26).mean()
    d["RSI14"] = (100 - 100 / (1 + rs)).fillna(50)
    d["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    d["Signal line"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["Volume MA20"] = d["Volume"].rolling(20).mean()
    d["r1"] = close.pct_change(fill_method=None).fillna(0)
    pos = {
        "MA26": (close > d["MA26"]).astype(float).shift(1).fillna(0),
        "MACD": (d["MACD"] > d["Signal line"]).astype(float).shift(1).fillna(0),
        "Volume": ((close > d["MA26"]) & (d["Volume"] > d["Volume MA20"])).astype(float).shift(1).fillna(0),
    }
    rsi_state, state = [], 0
    for value in d["RSI14"]:
        if value < 30:
            state = 1
        elif value > 55:
            state = 0
        rsi_state.append(state)
    pos["RSI"] = pd.Series(rsi_state, index=d.index).shift(1).fillna(0)
    pos["Buy hold"] = pd.Series(1.0, index=d.index)
    for strategy, exposure in pos.items():
        turnover = exposure.diff().abs().fillna(exposure.iloc[0])
        d[strategy + " net"] = exposure * d["r1"] - 0.001 * turnover
    return d


def build_session_frames(upload: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Validate an uploaded OHLCV CSV and return in-memory frames for this session."""
    required = {"Date", "Bank", "Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(upload.columns)
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))
    d = upload[list(required)].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d["Bank"] = d["Bank"].map(_normalise_bank)
    d = d.dropna(subset=["Date"])
    required_series = set(BANK_CODES + ["NIFTY"])
    missing_banks = sorted(required_series.difference(set(d.Bank)))
    if missing_banks:
        raise ValueError("Include all six bank codes and NIFTY rows: " + ", ".join(missing_banks))
    frames = {}
    for bank in BANK_CODES:
        q = _signal_frame(d.loc[d.Bank.eq(bank), ["Date", "Open", "High", "Low", "Close", "Volume"]])
        q.insert(1, "Bank", bank)
        frames[bank.lower() + "_signals"] = q
    # NIFTY is optional for bank-only trading/portfolio analysis.
    prices = pd.DataFrame({"Date": sorted(d.Date.unique())}).set_index("Date")
    for bank in BANK_CODES + ["NIFTY"]:
        q = d.loc[d.Bank.eq(bank)].sort_values("Date").drop_duplicates("Date").set_index("Date")
        if not q.empty:
            prices[bank] = pd.to_numeric(q.Close, errors="coerce")
    frames["daily_prices"] = prices.reset_index()
    frames["common_returns"] = prices.pct_change(fill_method=None).reset_index()
    frames["ohlcv"] = d.loc[d.Bank.isin(BANK_CODES),
                              ["Date", "Bank", "Open", "High", "Low", "Close", "Volume"]].copy()
    return frames
