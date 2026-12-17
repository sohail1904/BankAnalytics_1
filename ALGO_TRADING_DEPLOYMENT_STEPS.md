# Algorithmic Trading Lab deployment checklist

1. Upload the complete BankAnalytics public release contents, not only `app.py`.
2. Preserve `algo_trading_engine.py`, `algo_trading_pages.py`, `sixbank_pages.py`, `market_data.py`, `requirements.txt`, `data/` and `figures/`.
3. The public default uses synthetic OHLCV data. Do not replace it with actual vendor/exchange prices unless public display/redistribution rights are confirmed.
4. Verify the bank selector supports all six banks and Advanced Algorithmic Trading Lab shows entry/exit markers, stop/target levels and the trade ledger. Also verify sections: smart exits/position sizing, transaction costs/slippage, parameter optimization, market-regime robustness and latest signal monitor.
5. Verify the public synthetic-data banner is visible.
6. Yahoo Finance remains disabled unless the required permission has been obtained and the explicit Streamlit secret is configured outside GitHub.
