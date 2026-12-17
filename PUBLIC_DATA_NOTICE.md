# Public data notice

The public BankAnalytics release uses deterministic synthetic daily market data for all six banks and a synthetic Nifty 50 proxy. All daily stock/index prices, OHLCV bars, returns, technical indicators, trading signals, backtest results, classifier inputs/outputs, CAPM estimates, event-study outputs, six-bank portfolio estimates and daily risk metrics in the release are generated from synthetic data. They are not actual NSE or Yahoo Finance observations.

The synthetic dataset is intended to let visitors explore the application's features without publishing actual market prices where no public-display/redistribution licence has been obtained. Synthetic values must not be used for investment decisions or represented as real market history.

The six-bank annual fundamental dataset is a separate supplied project input. Its public redistribution rights, source provenance, definitions and units have not been independently established by this release. Confirm the rights and accuracy of those inputs before relying on or further redistributing them.

The application includes an optional Yahoo Finance connector for the six bank symbols and Nifty, disabled by default. It must remain disabled unless written permission specifically permits automated access and public display/redistribution for the intended deployment. The yfinance package is an unofficial client, not an official Yahoo Finance API.

A session-only CSV upload is available for visitors who have their own authorization to use the uploaded data. The file must contain all six bank codes and NIFTY. Uploads are processed in memory and are not saved in the repository. Six-bank machine-learning models are retrained when the ML page is opened; portfolio and risk outputs are recalculated from the session's uploaded returns.
