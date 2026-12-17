"""Run numerical smoke tests for the Advanced Algorithmic Trading Lab."""
from pathlib import Path
import pandas as pd
import numpy as np
from algo_trading_engine import prepare_ohlcv, build_signal, default_costs, backtest_atr, optimize_parameters, regime_robustness, latest_signal
ROOT=Path(__file__).parent
raw=pd.read_csv(ROOT/'data'/'ohlcv.csv')
prices=pd.read_csv(ROOT/'data'/'daily_prices.csv')
prices['Date']=pd.to_datetime(prices['Date'])
nifty=prices.set_index('Date')['NIFTY']
for bank in ['DHANBANK','CUB','MAHABANK','SOUTHBANK','KARURVYSYA','KTKBANK']:
    d=prepare_ohlcv(raw.loc[raw.Bank.eq(bank)].copy())
    assert len(d)>250 and d['Date'].is_monotonic_increasing
    for strategy,params in [
        ('MA crossover',{'fast':12,'slow':26}),
        ('RSI mean reversion',{'entry':30,'exit':55}),
        ('MACD momentum',{'macd_fast':12,'macd_slow':26,'macd_signal':9}),
        ('Volume-confirmed MA',{'fast':12,'slow':26}),
    ]:
        desired=build_signal(d,strategy,**params)
        curve,metrics,trades=backtest_atr(d,desired,100000,1,50,2,2,True,default_costs(),.06)
        assert len(curve)==len(d)
        assert np.isfinite(curve['Equity']).all()
        assert (curve['Equity']>=0).all()
        assert metrics['Trades']==len(trades)
    grid,selected=optimize_parameters(d,.06,10)
    assert len(grid)==29
    assert selected['test_start']>selected['validation_start']
    series,regimes=regime_robustness(d,nifty,build_signal(d,'MA crossover',fast=12,slow=26),.06,10)
    assert set(regimes['Market regime']).issubset({'Bull','Bear','Sideways'})
    latest=latest_signal(d,'MA crossover',fast=12,slow=26)
    assert latest['Signal'] in {'BUY','SELL','HOLD'}
    print(bank, 'PASS', 'OHLCV rows=',len(d),'parameter candidates=',len(grid),'regimes=',len(regimes),'latest=',latest['Signal'],str(latest['As of date'].date()))
print('All algorithmic trading engine checks passed.')
