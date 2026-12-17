# Advanced Algorithmic Trading Lab — public demo notes

The original algorithmic-trading enhancements remain in this release and are available for all six banks:

- ATR(14)-based initial stop-loss
- Reward/risk take-profit target
- Optional ATR trailing stop
- Risk-budget and maximum-allocation position sizing
- Editable brokerage, exchange charge, SEBI fee, sell-side STT, buy-side stamp duty, GST and slippage assumptions
- Chronological parameter search with a separate holdout segment
- Bull/bear/sideways regime robustness analysis
- Latest completed-session BUY/SELL/HOLD signal monitor
- Trade-by-trade ledger and downloadable research outputs
- Price chart with green buy-entry markers, red sell-exit markers and dashed ATR stop-loss / take-profit levels
- Six-bank OHLCV coverage and six-bank Excel backtest workbook

**Data notice:** The public release's OHLCV data is synthetic demonstration data. It is not actual exchange or Yahoo Finance data. Backtest results are software demonstrations only. The latest signal is the latest synthetic completed session, not a live quote or trade recommendation.

Execution assumptions: signals use completed sessions; entries are approximated at the next session's open; OHLC bars test stop/target levels; when both barriers are touched in one bar, stop-first handling is used; slippage worsens fills; shares are whole-number, long-only and unleveraged; remaining positions are liquidated at the final close for reporting.

Transaction-cost defaults are illustrative and editable, not a broker quote or verified current statutory schedule. No live order routing, market impact, order-book depth, partial fills, circuit limits or guaranteed execution is modelled.
