from pathlib import Path
import pandas as pd
from algo_trading_engine import (prepare_ohlcv, build_signal, default_costs, backtest_atr,
                                optimize_parameters, regime_robustness, latest_signal)
ROOT=Path(__file__).parent
raw=pd.read_csv(ROOT/'data'/'ohlcv.csv')
prices=pd.read_csv(ROOT/'data'/'daily_prices.csv')
prices['Date']=pd.to_datetime(prices['Date'])
nifty=prices.set_index('Date')['NIFTY']
costs=default_costs()
summary=[]; signals=[]; sheets={}
for bank in ['DHANBANK','CUB','MAHABANK','SOUTHBANK','KARURVYSYA','KTKBANK']:
    d=prepare_ohlcv(raw.loc[raw.Bank.eq(bank)].copy())
    pos=build_signal(d,'MA crossover',fast=12,slow=26)
    curve,metrics,trades=backtest_atr(d,pos,100000,1.0,50.0,2.0,2.0,True,costs,.06)
    summary.append({'Bank':bank,'Default strategy':'MA crossover 12/26','Initial capital (INR)':100000,
                    'Risk per trade (%)':1.0,'Max allocation (%)':50,'Stop ATR multiple':2,'Reward/risk':2,
                    **metrics})
    sheets[f'{bank[:5]}_ATR_Curve']=curve
    sheets[f'{bank[:5]}_Trades']=trades
    grid,selected=optimize_parameters(d,.06,10.0)
    sheets[f'{bank[:5]}_Opt_Grid']=grid
    sheets[f'{bank[:5]}_Regimes_Daily'],regime=regime_robustness(d,nifty,pos,.06,10.0)
    sheets[f'{bank[:5]}_Regime_Summary']=regime
    signals.append(latest_signal(d,'MA crossover',fast=12,slow=26))
    for strategy,params in [('RSI mean reversion',{'entry':30,'exit':55}),
                            ('MACD momentum',{'macd_fast':12,'macd_slow':26,'macd_signal':9}),
                            ('Volume-confirmed MA',{'fast':12,'slow':26})]:
        sig=build_signal(d,strategy,**params)
        _,m,t=backtest_atr(d,sig,100000,1.0,50.0,2.0,2.0,True,costs,.06)
        summary.append({'Bank':bank,'Default strategy':strategy, 'Initial capital (INR)':100000,
                        'Risk per trade (%)':1.0,'Max allocation (%)':50,'Stop ATR multiple':2,'Reward/risk':2,
                        **m})
sheets['OHLCV_Data']=raw
sheets['Default_Strategy_Summary']=pd.DataFrame(summary)
sheets['Latest_Signals']=pd.DataFrame(signals)
sheets['Cost_Assumptions']=pd.DataFrame([{'Assumption':k,'Default value':v,'Unit':'bps / side' if k.endswith('_bps') else ('%' if k=='gst_pct' else 'rate')} for k,v in costs.items()])
method=pd.DataFrame([
('Signals','Indicator values are calculated at the close; positions are shifted one session and entered at the next session open proxy.'),
('ATR','ATR14 is calculated from True Range = max(High-Low, abs(High-prevClose), abs(Low-prevClose)).'),
('Stops','Initial stop distance = ATR multiple × previous-session ATR. Take-profit = reward/risk multiple × stop distance.'),
('Intraday ambiguity','If both stop and target are crossed within the same OHLC bar, the backtest assumes the stop was hit first.'),
('Position sizing','Shares = min(risk budget / stop distance, maximum allocation budget / entry price), rounded down to whole shares.'),
('Costs','Brokerage, exchange charges, SEBI fee, STT sell-side, stamp duty buy-side and GST are editable illustrative assumptions; slippage worsens fill prices.'),
('Optimization','29 candidate parameter sets. Middle 20% validation selects parameters; final 20% is reported as a holdout test. No retuning on holdout.'),
('Regimes','Bull/bear/sideways uses the prior 63-session Nifty 50 return, with +3% and -3% thresholds. First 63 observations are excluded.'),
('Signal monitor','Latest available completed OHLCV date only; not a real-time feed and does not send orders.'),
('Limitations','Public release uses synthetic OHLCV demo prices, not actual exchange/vendor observations. No market impact, liquidity constraints, taxes beyond listed assumptions, or guaranteed fills.')],columns=['Topic','Method / limitation'])
sheets['Methodology']=method
out=ROOT/'BankAnalytics_Algorithmic_Trading_Results.xlsx'
with pd.ExcelWriter(out,engine='openpyxl') as writer:
    for name,df in sheets.items():
        safe=name[:31]
        df.to_excel(writer,sheet_name=safe,index=False)
    for ws in writer.book.worksheets:
        ws.freeze_panes='A2'
        ws.auto_filter.ref=ws.dimensions
        for col in ws.columns:
            max_len=max((len(str(c.value)) if c.value is not None else 0) for c in list(col)[:300])
            ws.column_dimensions[col[0].column_letter].width=min(max(max_len+2,12),48)
print(out, out.stat().st_size)
