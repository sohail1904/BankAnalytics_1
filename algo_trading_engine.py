"""Research-only algorithmic trading engine for BankAnalytics.

All signals are generated from completed historical sessions. Entries are modelled
at the following session's open; exits use OHLC bars and conservative stop-first
handling when both stop and target are touched intraday. Costs are configurable
assumptions, not a broker quote or statement of current statutory rates.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d = d[(d["Open"] > 0) & (d["High"] > 0) & (d["Low"] > 0) & (d["Close"] > 0)]
    d["Prev Close"] = d["Close"].shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Prev Close"]).abs(),
        (d["Low"] - d["Prev Close"]).abs(),
    ], axis=1).max(axis=1)
    d["TR"] = tr
    d["ATR14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI14"] = 100 - 100 / (1 + rs)
    d["RSI14"] = d["RSI14"].fillna(50)
    d["Return"] = d["Close"].pct_change().fillna(0)
    d["VolumeMA20"] = d["Volume"].rolling(20, min_periods=10).mean()
    d["MACD"] = d["Close"].ewm(span=12, adjust=False).mean() - d["Close"].ewm(span=26, adjust=False).mean()
    d["MACDSignal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    return d


def build_signal(d: pd.DataFrame, strategy: str = "MA crossover", **p) -> pd.Series:
    """Return close-of-session desired exposure (0/1); execution shifts it one session."""
    close = d["Close"]
    if strategy == "MA crossover":
        fast, slow = int(p.get("fast", 12)), int(p.get("slow", 26))
        f = close.rolling(fast, min_periods=fast).mean()
        s = close.rolling(slow, min_periods=slow).mean()
        pos = (f > s).astype(float)
    elif strategy == "RSI mean reversion":
        entry, exit_ = float(p.get("entry", 30)), float(p.get("exit", 55))
        out, state = [], 0.0
        for v in d["RSI14"].fillna(50):
            if v < entry:
                state = 1.0
            elif v > exit_:
                state = 0.0
            out.append(state)
        pos = pd.Series(out, index=d.index, dtype=float)
    elif strategy == "MACD momentum":
        mf, ms, sig = int(p.get("macd_fast", 12)), int(p.get("macd_slow", 26)), int(p.get("macd_signal", 9))
        macd = close.ewm(span=mf, adjust=False).mean() - close.ewm(span=ms, adjust=False).mean()
        line = macd.ewm(span=sig, adjust=False).mean()
        pos = (macd > line).astype(float)
    elif strategy == "Volume-confirmed MA":
        fast, slow = int(p.get("fast", 12)), int(p.get("slow", 26))
        f = close.rolling(fast, min_periods=fast).mean()
        s = close.rolling(slow, min_periods=slow).mean()
        vol_ok = d["Volume"] > d["VolumeMA20"]
        pos = ((f > s) & vol_ok).astype(float)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return pos.fillna(0.0).astype(float)


def default_costs() -> dict:
    # Explicitly illustrative assumptions; users can change every component.
    return {
        "brokerage_bps": 3.0,
        "exchange_bps": 0.35,
        "sebi_bps": 0.01,
        "stt_sell_bps": 10.0,
        "stamp_buy_bps": 1.5,
        "gst_pct": 18.0,
        "slippage_bps": 5.0,
    }


def cost_breakdown(notional: float, side: str, costs: dict) -> dict:
    brokerage = notional * costs["brokerage_bps"] / 10000
    exchange = notional * costs["exchange_bps"] / 10000
    sebi = notional * costs["sebi_bps"] / 10000
    stt = notional * costs["stt_sell_bps"] / 10000 if side == "SELL" else 0.0
    stamp = notional * costs["stamp_buy_bps"] / 10000 if side == "BUY" else 0.0
    gst = (brokerage + exchange + sebi) * costs["gst_pct"] / 100
    return {"Brokerage": brokerage, "Exchange charges": exchange, "SEBI charges": sebi,
            "STT": stt, "Stamp duty": stamp, "GST": gst,
            "Total charges": brokerage + exchange + sebi + stt + stamp + gst}


def _metrics(equity: pd.Series, trade_pnls: list[float], rf_annual: float = 0.06) -> dict:
    equity = pd.Series(equity, dtype=float).dropna()
    rets = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(equity) < 2:
        return {"Cumulative return": np.nan, "Annualized return": np.nan, "Annualized volatility": np.nan,
                "Sharpe": np.nan, "Max drawdown": np.nan, "Trades": len(trade_pnls), "Win rate": np.nan,
                "Profit factor": np.nan, "Expectancy (INR)": np.nan, "Average holding days": np.nan}
    years = len(rets) / 252
    ann = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else np.nan
    vol = rets.std(ddof=1) * np.sqrt(252) if len(rets) > 1 else np.nan
    sharpe = (ann - rf_annual) / vol if pd.notna(vol) and vol > 0 else np.nan
    dd = equity / equity.cummax() - 1
    wins = [x for x in trade_pnls if x > 0]
    losses = [x for x in trade_pnls if x < 0]
    pf = sum(wins) / abs(sum(losses)) if losses else (np.inf if wins else np.nan)
    return {"Cumulative return": equity.iloc[-1] / equity.iloc[0] - 1,
            "Annualized return": ann, "Annualized volatility": vol, "Sharpe": sharpe,
            "Max drawdown": dd.min(), "Trades": len(trade_pnls),
            "Win rate": len(wins) / len(trade_pnls) if trade_pnls else np.nan,
            "Profit factor": pf, "Expectancy (INR)": np.mean(trade_pnls) if trade_pnls else np.nan}


def backtest_atr(d: pd.DataFrame, desired_position: pd.Series, initial_capital: float = 100000,
                 risk_pct: float = 1.0, max_allocation_pct: float = 50.0,
                 atr_multiple: float = 2.0, reward_risk: float = 2.0,
                 trailing_stop: bool = True, costs: dict | None = None,
                 rf_annual: float = 0.06) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Long-only OHLC stop/target simulation. Signal is known at prior close, entry at next open."""
    costs = costs or default_costs()
    q = d.copy().reset_index(drop=True)
    sig = pd.Series(desired_position).reindex(d.index).fillna(0).astype(float).shift(1).fillna(0).to_numpy()
    cash, qty, entry_fill, entry_cost, entry_date, entry_fees = float(initial_capital), 0, np.nan, 0.0, None, 0.0
    stop = target = np.nan
    trade_pnls, holding_days, trades, rows = [], [], [], []
    current_trade = None
    equity_prev = float(initial_capital)

    def fill_price(raw: float, side: str) -> float:
        slip = costs["slippage_bps"] / 10000
        return raw * (1 + slip) if side == "BUY" else raw * (1 - slip)

    def close_position(raw_exit: float, date, reason: str):
        nonlocal cash, qty, entry_cost, current_trade, entry_date, entry_fill, entry_fees, stop, target
        px = fill_price(float(raw_exit), "SELL")
        notional = qty * px
        fees = cost_breakdown(notional, "SELL", costs)
        proceeds = notional - fees["Total charges"]
        cash += proceeds
        pnl = proceeds - entry_cost
        trade_pnls.append(pnl)
        hold = (pd.Timestamp(date) - pd.Timestamp(entry_date)).days if entry_date is not None else np.nan
        holding_days.append(hold)
        trades.append({"Entry date": entry_date, "Exit date": date, "Entry fill": entry_fill,
                       "Exit fill": px, "Quantity": qty, "Exit reason": reason,
                       "Net P&L (INR)": pnl, "Holding calendar days": hold,
                       "Entry charges (INR)": entry_fees, "Exit charges (INR)": fees["Total charges"]})
        qty, entry_cost, entry_fill, entry_date, current_trade, entry_fees = 0, 0.0, np.nan, None, None, 0.0
        stop = target = np.nan

    for i, row in q.iterrows():
        date = row["Date"]
        op, hi, lo, cl = map(float, [row["Open"], row["High"], row["Low"], row["Close"]])
        action = "HOLD"
        exited_today = False
        # Check existing position for overnight gaps and intraday barriers.
        if qty > 0:
            exit_raw, reason = None, None
            if op <= stop:
                exit_raw, reason = op, "Gap through stop-loss"
            elif op >= target:
                exit_raw, reason = op, "Gap through take-profit"
            elif lo <= stop and hi >= target:
                exit_raw, reason = stop, "Stop-loss (both barriers touched; conservative stop-first)"
            elif lo <= stop:
                exit_raw, reason = stop, "ATR stop-loss"
            elif hi >= target:
                exit_raw, reason = target, "Take-profit"
            elif sig[i] <= 0:
                exit_raw, reason = op, "Strategy exit signal"
            if exit_raw is not None:
                close_position(exit_raw, date, reason)
                action, exited_today = "SELL", True

        # New entry only if flat, desired exposure is long, and no same-day re-entry after exit.
        if qty == 0 and sig[i] > 0 and not exited_today:
            atr_prev = float(q.loc[i-1, "ATR14"]) if i > 0 and pd.notna(q.loc[i-1, "ATR14"]) else np.nan
            if np.isfinite(atr_prev) and atr_prev > 0:
                raw_entry = op
                buy_fill = fill_price(raw_entry, "BUY")
                stop_distance = atr_multiple * atr_prev
                risk_budget = cash * (risk_pct / 100)
                risk_qty = int(np.floor(risk_budget / stop_distance)) if stop_distance > 0 else 0
                alloc_budget = cash * (max_allocation_pct / 100)
                alloc_qty = int(np.floor(alloc_budget / buy_fill)) if buy_fill > 0 else 0
                candidate_qty = max(0, min(risk_qty, alloc_qty))
                while candidate_qty > 0:
                    buy_notional = candidate_qty * buy_fill
                    fees = cost_breakdown(buy_notional, "BUY", costs)
                    if buy_notional + fees["Total charges"] <= cash:
                        break
                    candidate_qty -= 1
                if candidate_qty > 0:
                    qty = candidate_qty
                    notional = qty * buy_fill
                    fees = cost_breakdown(notional, "BUY", costs)
                    cash -= notional + fees["Total charges"]
                    entry_cost = notional + fees["Total charges"]
                    entry_fees = fees["Total charges"]
                    entry_fill, entry_date = buy_fill, date
                    stop = raw_entry - stop_distance
                    target = raw_entry + stop_distance * reward_risk
                    current_trade = {"Entry": date}
                    action = "BUY"
                    # Check same-session stop/target after an open entry; stop wins ambiguous bars.
                    exit_raw, reason = None, None
                    if op <= stop:
                        exit_raw, reason = op, "Entry-day gap stop"
                    elif lo <= stop and hi >= target:
                        exit_raw, reason = stop, "Entry-day stop (both barriers touched)"
                    elif lo <= stop:
                        exit_raw, reason = stop, "Entry-day ATR stop-loss"
                    elif hi >= target:
                        exit_raw, reason = target, "Entry-day take-profit"
                    if exit_raw is not None:
                        close_position(exit_raw, date, reason)
                        action = "BUY + SELL"

        # Trail only after today's range has been checked, so today's close cannot move today's stop.
        if qty > 0 and trailing_stop and pd.notna(row["ATR14"]):
            stop = max(stop, cl - atr_multiple * float(row["ATR14"]))

        equity = cash + qty * cl
        daily_ret = equity / equity_prev - 1 if equity_prev else 0.0
        equity_prev = equity
        rows.append({"Date": date, "Open": op, "High": hi, "Low": lo, "Close": cl,
                     "Desired position (prior close)": sig[i], "Action": action, "Quantity": qty,
                     "Stop loss": stop if qty else np.nan, "Take profit": target if qty else np.nan,
                     "ATR14": row["ATR14"], "Cash": cash, "Equity": equity, "Daily return": daily_ret})

    # Liquidate any open position at the final close, including sell-side costs.
    if qty > 0:
        close_position(float(q.iloc[-1]["Close"]), q.iloc[-1]["Date"], "End-of-data liquidation")
        rows[-1]["Action"] = str(rows[-1]["Action"]) + " + FINAL EXIT"
        rows[-1]["Quantity"] = 0
        rows[-1]["Stop loss"] = np.nan
        rows[-1]["Take profit"] = np.nan
        rows[-1]["Cash"] = cash
        rows[-1]["Equity"] = cash
        prev_eq = rows[-2]["Equity"] if len(rows) > 1 else float(initial_capital)
        rows[-1]["Daily return"] = cash / prev_eq - 1 if prev_eq else 0.0
    curve = pd.DataFrame(rows)
    if len(curve):
        curve["Equity"] = curve["Equity"].astype(float)
        # Ensure the terminal liquidation is reflected in final equity.
        curve.loc[curve.index[-1], "Equity"] = cash
    metric_equity = pd.concat([pd.Series([float(initial_capital)]), curve["Equity"].reset_index(drop=True)], ignore_index=True)
    metrics = _metrics(metric_equity, trade_pnls, rf_annual)
    metrics["Average holding calendar days"] = float(np.mean(holding_days)) if holding_days else np.nan
    metrics["Total net P&L (INR)"] = float(cash - initial_capital)
    trade_df = pd.DataFrame(trades)
    return curve, metrics, trade_df


def simple_signal_returns(d: pd.DataFrame, desired: pd.Series, total_cost_bps_per_turnover: float = 10.0) -> pd.Series:
    pos = pd.Series(desired, index=d.index).shift(1).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    # Include final liquidation turnover as an end-of-sample cost.
    if len(turn):
        turn.iloc[-1] += abs(pos.iloc[-1])
    ret = d["Close"].pct_change().fillna(0.0)
    return pos * ret - (total_cost_bps_per_turnover / 10000) * turn


def return_metrics(r: pd.Series, rf_annual: float = 0.06) -> dict:
    r = pd.Series(r).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) == 0:
        return {"Observations": 0, "Return": np.nan, "Annualized return": np.nan,
                "Annualized volatility": np.nan, "Sharpe": np.nan, "Max drawdown": np.nan}
    eq = (1 + r).cumprod()
    vol = r.std(ddof=1) * np.sqrt(252) if len(r) > 1 else np.nan
    ann = (eq.iloc[-1] ** (252 / len(r)) - 1) if eq.iloc[-1] > 0 else np.nan
    sharpe = (ann - rf_annual) / vol if pd.notna(vol) and vol > 0 else np.nan
    return {"Observations": len(r), "Return": eq.iloc[-1] - 1, "Annualized return": ann,
            "Annualized volatility": vol, "Sharpe": sharpe, "Max drawdown": (eq / eq.cummax() - 1).min()}


def optimize_parameters(d: pd.DataFrame, rf_annual: float = 0.06, cost_bps: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Choose parameters on middle chronological validation slice; report final 20% test separately."""
    n = len(d)
    v0, t0 = int(n * .60), int(n * .80)
    if t0 <= v0 or n - t0 < 20:
        raise ValueError("Not enough observations for 60/20/20 chronological optimization split.")
    candidates = []
    for fast in [5, 8, 12, 16]:
        for slow in [20, 26, 40, 50]:
            if fast < slow:
                candidates.append(("MA crossover", {"fast": fast, "slow": slow}))
    for entry in [25, 30, 35]:
        for exit_ in [50, 55, 60]:
            candidates.append(("RSI mean reversion", {"entry": entry, "exit": exit_}))
    for mf, ms, sg in [(8, 21, 5), (12, 26, 9), (5, 35, 5), (10, 30, 7)]:
        candidates.append(("MACD momentum", {"macd_fast": mf, "macd_slow": ms, "macd_signal": sg}))
    rows = []
    for strategy, params in candidates:
        pos = build_signal(d, strategy, **params)
        net = simple_signal_returns(d, pos, cost_bps)
        vm = return_metrics(net.iloc[v0:t0], rf_annual)
        tm = return_metrics(net.iloc[t0:], rf_annual)
        rows.append({"Strategy": strategy, **params, "Validation Sharpe": vm["Sharpe"],
                     "Validation return": vm["Return"], "Validation drawdown": vm["Max drawdown"],
                     "Test Sharpe": tm["Sharpe"], "Test return": tm["Return"],
                     "Test drawdown": tm["Max drawdown"], "Test volatility": tm["Annualized volatility"]})
    out = pd.DataFrame(rows).sort_values("Validation Sharpe", ascending=False, na_position="last").reset_index(drop=True)
    best = out.iloc[0].to_dict()
    return out, {"validation_start": d.iloc[v0]["Date"], "test_start": d.iloc[t0]["Date"],
                 "selected_strategy": best["Strategy"], "selected_parameters": {k: best[k] for k in ["fast", "slow", "entry", "exit", "macd_fast", "macd_slow", "macd_signal"] if k in best and pd.notna(best[k])},
                 "validation_sharpe": best["Validation Sharpe"], "test_sharpe": best["Test Sharpe"],
                 "test_return": best["Test return"]}


def regime_robustness(d: pd.DataFrame, nifty: pd.Series, desired: pd.Series,
                      rf_annual: float = 0.06, cost_bps: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = d[["Date", "Close"]].copy().set_index("Date")
    q["Strategy return"] = simple_signal_returns(d, desired, cost_bps).to_numpy()
    n = pd.Series(nifty.values, index=pd.to_datetime(nifty.index)).sort_index()
    nret63 = n.pct_change(63, fill_method=None).shift(1).reindex(q.index)
    q["Market regime"] = np.select([nret63 > .03, nret63 < -.03], ["Bull", "Bear"], default="Sideways")
    q.loc[nret63.isna(), "Market regime"] = "Insufficient history"
    q["Buy & hold return"] = d["Close"].pct_change(fill_method=None).fillna(0).to_numpy()
    rows = []
    for reg, x in q.loc[q["Market regime"].ne("Insufficient history")].dropna(subset=["Strategy return"]).groupby("Market regime"):
        sr = x["Strategy return"].dropna()
        br = x["Buy & hold return"].dropna()
        s_vol = sr.std(ddof=1) * np.sqrt(252) if len(sr) > 1 else np.nan
        b_vol = br.std(ddof=1) * np.sqrt(252) if len(br) > 1 else np.nan
        s_sharpe = ((sr.mean() * 252 - rf_annual) / s_vol) if pd.notna(s_vol) and s_vol > 0 else np.nan
        b_sharpe = ((br.mean() * 252 - rf_annual) / b_vol) if pd.notna(b_vol) and b_vol > 0 else np.nan
        rows.append({"Market regime": reg, "Observations": len(x),
                     "Strategy average daily return": sr.mean(), "Strategy annualized volatility": s_vol,
                     "Strategy annualized Sharpe": s_sharpe, "Strategy positive-day rate": (sr > 0).mean(),
                     "Buy & hold average daily return": br.mean(), "Buy & hold annualized volatility": b_vol,
                     "Buy & hold annualized Sharpe": b_sharpe, "Buy & hold positive-day rate": (br > 0).mean()})
    return q.reset_index(), pd.DataFrame(rows)


def latest_signal(d: pd.DataFrame, strategy: str, **params) -> dict:
    pos = build_signal(d, strategy, **params)
    last = d.iloc[-1]
    now = int(pos.iloc[-1])
    prev = int(pos.iloc[-2]) if len(pos) > 1 else 0
    action = "BUY" if now == 1 and prev == 0 else "SELL" if now == 0 and prev == 1 else "HOLD"
    atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else np.nan
    return {"As of date": last["Date"], "Close": float(last["Close"]), "Strategy": strategy,
            "Signal": action, "Current rule exposure": now, "Previous rule exposure": prev,
            "RSI14": float(last["RSI14"]), "MACD": float(last["MACD"]),
            "MACD signal": float(last["MACDSignal"]), "ATR14": atr,
            "Illustrative stop (2 ATR)": float(last["Close"] - 2 * atr) if np.isfinite(atr) else np.nan,
            "Illustrative target (2R, 2 ATR stop)": float(last["Close"] + 4 * atr) if np.isfinite(atr) else np.nan,
            "Volume / 20d average": float(last["Volume"] / last["VolumeMA20"]) if pd.notna(last["VolumeMA20"]) and last["VolumeMA20"] else np.nan}
