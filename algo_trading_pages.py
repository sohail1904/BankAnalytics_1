"""Streamlit UI for the Advanced Algorithmic Trading Lab."""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from algo_trading_engine import (
    prepare_ohlcv, build_signal, default_costs, backtest_atr,
    cost_breakdown, optimize_parameters, regime_robustness, latest_signal,
    return_metrics, simple_signal_returns,
)

BANK_LABEL = {
    "DHANBANK": "Dhanlaxmi Bank", "CUB": "City Union Bank",
    "MAHABANK": "Bank of Maharashtra", "SOUTHBANK": "South Indian Bank",
    "KARURVYSYA": "Karur Vysya Bank", "KTKBANK": "Karnataka Bank",
}
STRATEGIES = ["MA crossover", "RSI mean reversion", "MACD momentum", "Volume-confirmed MA"]


def _fmt_pct(x):
    return "—" if pd.isna(x) else f"{x:.2%}"


def _download(df, name):
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{name}.csv", mime="text/csv", key=f"algo_dl_{name}")


def _strategy_params(strategy):
    if strategy == "MA crossover":
        a, b = st.columns(2)
        fast = a.selectbox("Fast moving average", [5, 8, 12, 16], index=2, key="algo_fast")
        slow = b.selectbox("Slow moving average", [20, 26, 40, 50], index=1, key="algo_slow")
        if fast >= slow:
            st.warning("Fast moving-average period must be shorter than the slow period.")
        return {"fast": fast, "slow": slow}
    if strategy == "RSI mean reversion":
        a, b = st.columns(2)
        entry = a.selectbox("RSI entry threshold", [20, 25, 30, 35], index=2, key="algo_rsi_entry")
        exit_ = b.selectbox("RSI exit threshold", [45, 50, 55, 60], index=2, key="algo_rsi_exit")
        return {"entry": entry, "exit": exit_}
    if strategy == "MACD momentum":
        cfg = st.selectbox("MACD configuration", ["12 / 26 / 9", "8 / 21 / 5", "5 / 35 / 5", "10 / 30 / 7"], key="algo_macd_cfg")
        vals = tuple(map(int, cfg.split(" / ")))
        return {"macd_fast": vals[0], "macd_slow": vals[1], "macd_signal": vals[2]}
    a, b = st.columns(2)
    fast = a.selectbox("Fast moving average", [5, 8, 12, 16], index=2, key="algo_vfast")
    slow = b.selectbox("Slow moving average", [20, 26, 40, 50], index=1, key="algo_vslow")
    return {"fast": fast, "slow": slow}


def _cost_controls():
    base = default_costs()
    with st.expander("Transaction-cost assumptions (editable)", expanded=False):
        st.caption("Illustrative research assumptions only. These are not verified current exchange, tax or broker rates. Confirm actual charges with your broker and the applicable rules before real trading.")
        c1, c2, c3 = st.columns(3)
        base["brokerage_bps"] = c1.number_input("Brokerage (bps / side)", 0.0, 100.0, base["brokerage_bps"], .5, key="algo_brokerage")
        base["exchange_bps"] = c2.number_input("Exchange charges (bps / side)", 0.0, 20.0, base["exchange_bps"], .05, key="algo_exchange")
        base["sebi_bps"] = c3.number_input("SEBI charges (bps / side)", 0.0, 2.0, base["sebi_bps"], .01, key="algo_sebi")
        c4, c5, c6 = st.columns(3)
        base["stt_sell_bps"] = c4.number_input("STT (bps, sell side)", 0.0, 50.0, base["stt_sell_bps"], .5, key="algo_stt")
        base["stamp_buy_bps"] = c5.number_input("Stamp duty (bps, buy side)", 0.0, 20.0, base["stamp_buy_bps"], .1, key="algo_stamp")
        base["gst_pct"] = c6.number_input("GST (%) on brokerage + exchange + SEBI", 0.0, 30.0, base["gst_pct"], .5, key="algo_gst")
        base["slippage_bps"] = st.number_input("Slippage (bps / side)", 0.0, 100.0, base["slippage_bps"], .5, key="algo_slippage")
    return base


def render_algo_lab(bank, load, rf_annual=0.06):
    st.header("Advanced Algorithmic Trading Lab")
    st.caption(f"{BANK_LABEL.get(bank, bank)} · Historical OHLCV demonstration · Long-only simulated strategies")
    raw = load("ohlcv")
    raw = raw.loc[raw["Bank"].eq(bank)].copy()
    if raw.empty:
        st.error("No OHLCV history is available for the selected bank. The OHLCV source file is required for ATR-based stops.")
        return
    d = prepare_ohlcv(raw)
    costs = _cost_controls()
    section = st.radio("Trading research area", ["Smart exits & position sizing", "Transaction costs & slippage",
                     "Parameter optimization", "Market-regime robustness", "Latest signal monitor"], horizontal=True,
                     key="algo_lab_section")
    st.divider()

    if section == "Smart exits & position sizing":
        st.subheader("ATR-based stop-loss, take-profit and dynamic position sizing")
        strategy = st.selectbox("Signal strategy", STRATEGIES, key="algo_stop_strategy")
        params = _strategy_params(strategy)
        c1, c2, c3 = st.columns(3)
        capital = c1.number_input("Initial virtual capital (₹)", 10000, 100000000, 100000, 5000, key="algo_capital")
        risk_pct = c2.slider("Capital risked per trade (%)", .25, 3.0, 1.0, .25, key="algo_risk_pct")
        max_alloc = c3.slider("Maximum position allocation (%)", 10, 100, 50, 5, key="algo_max_alloc")
        c4, c5, c6 = st.columns(3)
        atr_mult = c4.slider("Stop distance (ATR multiple)", 1.0, 4.0, 2.0, .25, key="algo_atr_mult")
        rr = c5.select_slider("Reward-to-risk target", options=[1.0, 1.5, 2.0, 2.5, 3.0], value=2.0, key="algo_rr")
        trailing = c6.toggle("Enable ATR trailing stop", value=True, key="algo_trailing")
        if strategy in ["MA crossover", "Volume-confirmed MA"] and params["fast"] >= params["slow"]:
            st.stop()
        desired = build_signal(d, strategy, **params)
        curve, metrics, trades = backtest_atr(d, desired, capital, risk_pct, max_alloc,
                                               atr_mult, rr, trailing, costs, rf_annual)
        cols = st.columns(4)
        cols[0].metric("Ending virtual equity", f"₹{curve.Equity.iloc[-1]:,.0f}")
        cols[1].metric("Net return", _fmt_pct(metrics["Cumulative return"]))
        cols[2].metric("Maximum drawdown", _fmt_pct(metrics["Max drawdown"]))
        cols[3].metric("Closed trades", f"{metrics['Trades']}")
        st.write("**Trade-quality metrics**")
        st.dataframe(pd.DataFrame([metrics]).style.format({k: "{:.2%}" for k in ["Cumulative return", "Annualized return", "Annualized volatility", "Max drawdown", "Win rate"]}), hide_index=True, use_container_width=True)
        st.line_chart(curve.set_index("Date")["Equity"], y_label="Virtual equity (₹)")
        st.markdown("**Interpretation:** The equity curve tracks simulated account value after the configured costs. Drawdowns represent declines from prior equity peaks and should be read alongside the trade ledger.")
        st.subheader("Price chart with simulated entry and exit points")
        price = d[["Date", "Close"]].copy()
        base_chart = alt.Chart(price).mark_line(color="#62A9E8", strokeWidth=1.8).encode(
            x=alt.X("Date:T", title="Session date"), y=alt.Y("Close:Q", title="Close price"),
            tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Close:Q", format=".2f")]
        )
        if not trades.empty:
            entries = trades[["Entry date", "Entry fill"]].rename(columns={"Entry date": "Date", "Entry fill": "Fill"})
            exits = trades[["Exit date", "Exit fill", "Exit reason"]].rename(columns={"Exit date": "Date", "Exit fill": "Fill"})
            entry_chart = alt.Chart(entries).mark_point(shape="triangle-up", filled=True, color="#21A179", size=110).encode(
                x="Date:T", y="Fill:Q", tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Fill:Q", format=".2f")]
            )
            exit_chart = alt.Chart(exits).mark_point(shape="triangle-down", filled=True, color="#E05A5A", size=110).encode(
                x="Date:T", y="Fill:Q", tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Fill:Q", format=".2f"), "Exit reason:N"]
            )
            levels = curve[["Date", "Stop loss", "Take profit"]].melt(
                "Date", var_name="Risk level", value_name="Level price"
            ).dropna()
            level_chart = alt.Chart(levels).mark_line(strokeDash=[5, 4], opacity=.65).encode(
                x="Date:T", y="Level price:Q", color=alt.Color("Risk level:N"),
                tooltip=["Date:T", "Risk level:N", alt.Tooltip("Level price:Q", format=".2f")]
            )
            st.altair_chart((base_chart + level_chart + entry_chart + exit_chart).interactive(), use_container_width=True)
            st.caption("Green upward triangles = simulated buy entries at the next session's open proxy. Red downward triangles = simulated sell exits at the modelled fill. Dashed lines = active ATR stop-loss and take-profit levels. These are historical backtest events, not live orders.")
        else:
            st.altair_chart(base_chart.interactive(), use_container_width=True)
            st.info("No completed trades were generated for this strategy and parameter set in the selected sample.")
        st.markdown("**Interpretation:** ATR adapts the stop distance to recent price movement. Position quantity is the smaller of (a) the quantity consistent with the selected capital-risk budget and (b) the maximum allocation cap. The simulator checks OHLC intraday barriers; if both stop and target are touched in one bar, it assumes the stop was hit first. Entries are at the next session's open proxy, not guaranteed executable fills.")
        st.subheader("Trade-by-trade ledger")
        st.dataframe(trades, hide_index=True, use_container_width=True)
        st.caption("A long-only educational simulation. Fractional shares, leverage and short selling are not used. Final open positions are liquidated at the final close for reporting.")
        _download(curve, f"{bank.lower()}_atr_backtest")
        if not trades.empty:
            _download(trades, f"{bank.lower()}_atr_trade_ledger")

    elif section == "Transaction costs & slippage":
        st.subheader("Detailed transaction-cost model")
        notional = st.number_input("Illustrative order value (₹)", 1000, 10000000, 100000, 1000, key="algo_cost_notional")
        buy = cost_breakdown(notional, "BUY", costs)
        sell = cost_breakdown(notional, "SELL", costs)
        breakdown = pd.DataFrame([{"Charge": k, "Buy side (₹)": buy[k], "Sell side (₹)": sell[k]}
                                  for k in ["Brokerage", "Exchange charges", "SEBI charges", "STT", "Stamp duty", "GST", "Total charges"]])
        st.dataframe(breakdown.style.format({"Buy side (₹)": "₹{:,.2f}", "Sell side (₹)": "₹{:,.2f}"}), hide_index=True)
        st.markdown("**Interpretation:** Brokerage, exchange and SEBI charges are applied on both sides in this simplified model; STT is applied to the sell side and stamp duty to the buy side. GST is applied to brokerage, exchange and SEBI charges. Slippage is reflected by worsening buy and sell fill prices, rather than being added as a separate fee line.")
        strategy = st.selectbox("Strategy for cost sensitivity", STRATEGIES, key="algo_cost_strategy")
        params = _strategy_params(strategy)
        if strategy in ["MA crossover", "Volume-confirmed MA"] and params["fast"] >= params["slow"]:
            st.stop()
        desired = build_signal(d, strategy, **params)
        capital = st.number_input("Initial capital for sensitivity test (₹)", 10000, 100000000, 100000, 5000, key="algo_cost_capital")
        rows = []
        for slip in [0, 2.5, 5, 10, 20, 30]:
            cfg = dict(costs); cfg["slippage_bps"] = float(slip)
            _, m, _ = backtest_atr(d, desired, capital, 1.0, 50.0, 2.0, 2.0, True, cfg, rf_annual)
            rows.append({"Slippage (bps / side)": slip, "Net return": m["Cumulative return"],
                         "Annualized volatility": m["Annualized volatility"], "Sharpe": m["Sharpe"],
                         "Total net P&L (₹)": m["Total net P&L (INR)"], "Trades": m["Trades"]})
        sens = pd.DataFrame(rows)
        st.dataframe(sens.style.format({"Net return": "{:.2%}", "Annualized volatility": "{:.2%}", "Sharpe": "{:.3f}", "Total net P&L (₹)": "₹{:,.0f}"}), hide_index=True)
        st.bar_chart(sens.set_index("Slippage (bps / side)")["Net return"], y_label="Net return")
        st.markdown("**Interpretation:** Higher slippage generally reduces simulated net performance because every entry and exit receives a less favourable fill. This sensitivity table holds the strategy signals and other fee assumptions constant; it is not a quote for actual execution costs.")
        _download(sens, f"{bank.lower()}_transaction_cost_sensitivity")

    elif section == "Parameter optimization":
        st.subheader("Chronological parameter search")
        cost_bps = st.slider("Aggregate cost assumption per unit turnover (bps)", 0.0, 50.0, 10.0, .5, key="algo_opt_cost")
        st.caption("The sample is divided chronologically: first 60% for indicator history/training context, next 20% for parameter selection, final 20% as a holdout test. Parameters are ranked on validation Sharpe, never on the final test segment.")
        grid, selected = optimize_parameters(d, rf_annual, cost_bps)
        a, b, c = st.columns(3)
        a.metric("Selected strategy", selected["selected_strategy"])
        b.metric("Validation Sharpe", f"{selected['validation_sharpe']:.3f}")
        c.metric("Final holdout Sharpe", f"{selected['test_sharpe']:.3f}")
        st.write(f"Validation begins **{pd.Timestamp(selected['validation_start']).date()}**; untouched final test begins **{pd.Timestamp(selected['test_start']).date()}**.")
        st.dataframe(grid.head(15).style.format({k: "{:.3f}" for k in ["Validation Sharpe", "Validation return", "Validation drawdown", "Test Sharpe", "Test return", "Test drawdown", "Test volatility"]}), hide_index=True, use_container_width=True)
        st.markdown("**Interpretation:** The top row is selected using the middle validation segment. The last 20% is shown separately to indicate how the selected parameters carried forward. A weaker holdout result than validation is a warning of parameter overfitting, not a reason to retune against the test period.")
        ma = grid[grid.Strategy.eq("MA crossover")].copy()
        if not ma.empty:
            pivot = ma.pivot(index="fast", columns="slow", values="Validation Sharpe")
            st.subheader("Moving-average validation Sharpe heatmap")
            st.dataframe(pivot.style.format("{:.3f}").background_gradient(cmap="RdYlGn", axis=None), use_container_width=True)
            st.markdown("**Interpretation:** The heatmap compares parameter combinations on the validation period only. Broad areas of similar performance are generally more robust than a single isolated high score.")
        _download(grid, f"{bank.lower()}_parameter_optimization")

    elif section == "Market-regime robustness":
        st.subheader("Strategy performance in bull, bear and sideways markets")
        strategy = st.selectbox("Strategy", STRATEGIES, key="algo_regime_strategy")
        params = _strategy_params(strategy)
        if strategy in ["MA crossover", "Volume-confirmed MA"] and params["fast"] >= params["slow"]:
            st.stop()
        nifty = load("daily_prices")[["Date", "NIFTY"]].dropna().copy()
        nifty["Date"] = pd.to_datetime(nifty["Date"])
        nifty = nifty.set_index("Date")["NIFTY"]
        curve, table = regime_robustness(d, nifty, build_signal(d, strategy, **params), rf_annual, 10.0)
        st.dataframe(table.style.format({c: "{:.2%}" for c in table.columns if "Return" in c or "volatility" in c.lower() or "drawdown" in c.lower()}), hide_index=True, use_container_width=True)
        st.markdown("**Interpretation:** Regimes are classified using the prior 63-session Nifty 50 return: above +3% is labelled bull, below −3% bear, and the middle range sideways. Strategy and buy-and-hold results are compared within each regime. This is a historical regime breakdown, not a prediction of the next regime.")
        st.line_chart(curve.set_index("Date")[["Strategy return", "Buy & hold return"]].rolling(21).sum(), y_label="Rolling 21-session return")
        st.markdown("**Interpretation:** The rolling return chart helps show whether the strategy's relative behaviour changes across market environments. Short windows are noisy and should be read alongside the summary table.")
        _download(table, f"{bank.lower()}_regime_robustness")
        _download(curve, f"{bank.lower()}_regime_daily_series")

    elif section == "Latest signal monitor":
        st.subheader("Latest completed-session signal monitor")
        st.warning("Historical-data monitor only — this is NOT a live market feed, real-time price quote or order-execution service.")
        strategy = st.selectbox("Signal rule", STRATEGIES, key="algo_monitor_strategy")
        params = _strategy_params(strategy)
        if strategy in ["MA crossover", "Volume-confirmed MA"] and params["fast"] >= params["slow"]:
            st.stop()
        signal = latest_signal(d, strategy, **params)
        cols = st.columns(4)
        cols[0].metric("Latest data date", pd.Timestamp(signal["As of date"]).strftime("%d %b %Y"))
        cols[1].metric("Latest close / price unit", f"{signal['Close']:.2f}")
        cols[2].metric("Rule status", signal["Signal"])
        cols[3].metric("RSI (14)", f"{signal['RSI14']:.1f}")
        st.dataframe(pd.DataFrame([signal]).drop(columns=["As of date"]), hide_index=True, use_container_width=True)
        st.markdown("**Interpretation:** BUY means the selected rule changed from flat to long at the latest completed close; SELL means it changed from long to flat; HOLD means no change in rule exposure. The displayed stop and target are illustrative ATR levels referenced to the latest close, not a recommendation or executable order level.")
        # Compact latest status across all available rule families.
        rows = []
        for name, cfg in [("MA crossover", {"fast": 12, "slow": 26}),
                          ("RSI mean reversion", {"entry": 30, "exit": 55}),
                          ("MACD momentum", {"macd_fast": 12, "macd_slow": 26, "macd_signal": 9}),
                          ("Volume-confirmed MA", {"fast": 12, "slow": 26})]:
            rows.append(latest_signal(d, name, **cfg))
        monitor = pd.DataFrame(rows)[["Strategy", "As of date", "Close", "Signal", "RSI14", "ATR14", "Volume / 20d average"]]
        st.subheader("Cross-strategy signal summary")
        st.dataframe(monitor, hide_index=True, use_container_width=True)
        st.caption("Signals update only when the source OHLCV dataset is refreshed with a new completed session.")
        _download(monitor, f"{bank.lower()}_latest_signal_monitor")
