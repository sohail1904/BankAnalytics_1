"""Generate deterministic synthetic market data for the public demo build.
No actual exchange or vendor prices are embedded in this release.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(20261216)
dates = pd.bdate_range('2021-01-04', '2026-12-11')
n = len(dates)
# Synthetic market regimes: calm, stressed and recovery periods. These are generated
# solely for demonstration and do not attempt to reproduce actual market returns.
market_mu = np.where((dates.year == 2022), -0.00005, np.where(dates.year >= 2024, 0.00035, 0.00025))
market_vol = np.where(dates.year == 2022, 0.014, 0.010)
market_r = market_mu + market_vol * rng.standard_normal(n)
# Add a few deterministic synthetic volatility clusters.
for start, end, scale in [('2022-02-01','2022-04-15',1.7),('2024-04-01','2024-06-30',1.5),('2025-03-01','2025-04-30',1.4)]:
    mask = (dates >= start) & (dates <= end)
    market_r[mask] = market_mu[mask] + market_vol[mask] * scale * rng.standard_normal(mask.sum())

def make_bank(name, start, beta, idio, drift):
    eps = rng.standard_normal(n)
    ret = drift + beta * market_r + idio * eps
    # A small synthetic volatility cluster, independent of any real event.
    mask = (dates >= '2022-02-01') & (dates <= '2022-04-15')
    ret[mask] = drift + beta * market_r[mask] + idio * 1.5 * eps[mask]
    close = start * np.exp(np.cumsum(ret))
    overnight = rng.normal(0, idio * .22, n)
    op = np.r_[close[0] * (1 + overnight[0]), close[:-1] * (1 + overnight[1:])]
    intraday = np.abs(rng.normal(idio * .75, idio * .25, n))
    high = np.maximum(op, close) * (1 + intraday)
    low = np.minimum(op, close) * (1 - intraday)
    volume_base = {'DHANBANK': 450000, 'CUB': 900000, 'MAHABANK': 1200000,
                   'SOUTHBANK': 800000, 'KARURVYSYA': 500000, 'KTKBANK': 650000}.get(name, 600000)
    volume = np.maximum(1000, rng.lognormal(np.log(volume_base), .38, n)).astype(int)
    d = pd.DataFrame({'Date': dates, 'Open': op, 'High': high, 'Low': low, 'Close': close, 'Volume': volume})
    return d

banks = {
    'DHANBANK': make_bank('DHANBANK', 30.0, 1.15, .018, .00018),
    'CUB': make_bank('CUB', 140.0, .88, .011, .00024),
    'MAHABANK': make_bank('MAHABANK', 45.0, 1.02, .014, .00022),
    'SOUTHBANK': make_bank('SOUTHBANK', 25.0, 1.08, .017, .00020),
    'KARURVYSYA': make_bank('KARURVYSYA', 160.0, .82, .012, .00025),
    'KTKBANK': make_bank('KTKBANK', 120.0, .94, .013, .00021),
}
market_close = 18000 * np.exp(np.cumsum(market_r))
prices = pd.DataFrame({'Date': dates, **{bank: frame.Close for bank, frame in banks.items()}, 'NIFTY': market_close})
prices.to_csv(DATA/'daily_prices.csv', index=False)
returns = prices.set_index('Date').pct_change(fill_method=None).reset_index()
returns.columns = ['Date'] + list(banks.keys()) + ['NIFTY']
returns.to_csv(DATA/'common_returns.csv', index=False)

all_ohlcv=[]
for bank, frame in banks.items():
    q = frame.copy()
    close=q.Close
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(com=13,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(com=13,min_periods=14).mean()
    rs=gain/loss.replace(0,np.nan)
    q['MA12']=close.rolling(12).mean(); q['MA26']=close.rolling(26).mean()
    q['RSI14']=(100-100/(1+rs)).fillna(50)
    q['MACD']=close.ewm(span=12,adjust=False).mean()-close.ewm(span=26,adjust=False).mean()
    q['Signal line']=q.MACD.ewm(span=9,adjust=False).mean()
    q['Volume MA20']=q.Volume.rolling(20).mean()
    q['r1']=close.pct_change().fillna(0)
    positions={}
    positions['MA26']=(close>q.MA26).astype(float).shift(1).fillna(0)
    # Stateful RSI: enter below 30, exit above 55.
    rsi_pos=[]; state=0
    for value in q.RSI14:
        if value<30: state=1
        elif value>55: state=0
        rsi_pos.append(state)
    positions['RSI']=pd.Series(rsi_pos,index=q.index).shift(1).fillna(0)
    positions['MACD']=(q.MACD>q['Signal line']).astype(float).shift(1).fillna(0)
    positions['Volume']=((close>q.MA26)&(q.Volume>q['Volume MA20'])).astype(float).shift(1).fillna(0)
    positions['Buy hold']=pd.Series(1.0,index=q.index)
    for strategy,pos in positions.items():
        turn=pos.diff().abs().fillna(pos.iloc[0])
        q[strategy+' net']=pos*q.r1-.001*turn
    # Legacy modules expect a common set of fields and net-return series.
    q['MA26 net']=q['MA26 net']; q['RSI net']=q['RSI net']; q['MACD net']=q['MACD net']; q['Volume net']=q['Volume net']; q['Buy hold net']=q['Buy hold net']
    q.to_csv(DATA/(bank.lower()+'_signals.csv'),index=False)
    all_ohlcv.append(frame.assign(Bank=bank))

pd.concat(all_ohlcv,ignore_index=True)[['Date','Bank','Open','High','Low','Close','Volume']].to_csv(DATA/'ohlcv.csv',index=False)

# Rebuild the original strategy comparison table from the synthetic signals.
rows=[]
for bank in banks:
    q=pd.read_csv(DATA/(bank.lower()+'_signals.csv'))
    for s in ['MA26','RSI','MACD','Volume','Buy hold']:
        r=q[s+' net'].dropna(); eq=(1+r).cumprod(); vol=r.std()*np.sqrt(252)
        dd=eq/eq.cummax().clip(lower=1)-1
        rows.append({'Bank':bank,'Strategy':s,'Days':len(r),'Cumulative return':eq.iloc[-1]-1,
                     'Annual mean':r.mean()*252,'Volatility':vol,'Sharpe':(r.mean()*252-.06)/vol if vol else np.nan,
                     'Max drawdown':dd.min()})
pd.DataFrame(rows).to_csv(DATA/'strategy_comparison.csv',index=False)

# Annual compounded return comparison, including the synthetic benchmark.
ret=prices.set_index('Date').pct_change(fill_method=None)
annual=(1+ret).groupby(ret.index.year).prod()-1
annual.index.name='Date'; annual.reset_index().to_csv(DATA/'year_comparison.csv',index=False)

# Synthetic ARDL/ADL diagnostics with HAC standard errors.
lag_rows=[]; coef_rows=[]
for bank in ['DHANBANK','CUB']:
    y=returns.set_index('Date')[bank]
    m=returns.set_index('Date')['NIFTY']
    base=pd.DataFrame({'y':y,'own1':y.shift(1),'market':m})
    for q in [1,2,3,5]:
        x=base.copy()
        for j in range(1,q+1): x[f'm{j}']=m.shift(j)
        x=x.dropna(); cut=int(.7*len(x)); train=x.iloc[:cut]; test=x.iloc[cut:]
        cols=['own1','market']+[f'm{j}' for j in range(1,q+1)]
        fit=sm.OLS(train.y,sm.add_constant(train[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':5})
        pred=fit.predict(sm.add_constant(test[cols],has_constant='add'))
        rss=float(np.sum(fit.resid**2)); nobs=len(train); k=len(cols)+1
        aic=nobs*np.log(max(rss/nobs,1e-12))+2*k
        lag_rows.append({'Bank':bank,'Market lags':q,'Train n':len(train),'Test n':len(test),'R2':fit.rsquared,'AIC':aic,'Test RMSE':float(np.sqrt(np.mean((test.y-pred)**2))),'Long run return multiplier':float((fit.params['market']+sum(fit.params.get(f'm{j}',0) for j in range(1,q+1)))/(1-fit.params['own1']))})
    best_q=min([1,2,3,5],key=lambda q:next(z['AIC'] for z in lag_rows if z['Bank']==bank and z['Market lags']==q))
    x=base.copy()
    for j in range(1,best_q+1): x[f'm{j}']=m.shift(j)
    x=x.dropna();cut=int(.7*len(x));train=x.iloc[:cut];cols=['own1','market']+[f'm{j}' for j in range(1,best_q+1)]
    fit=sm.OLS(train.y,sm.add_constant(train[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':5})
    for term in ['const']+cols:
        coef_rows.append({'Bank':bank,'Lag':best_q,'Term':term,'Coefficient':fit.params[term],'HAC SE':fit.bse[term],'p value':fit.pvalues[term]})
pd.DataFrame(lag_rows).to_csv(DATA/'lag_comparison.csv',index=False)
pd.DataFrame(coef_rows).to_csv(DATA/'lag_coefficients.csv',index=False)

# Metadata used by the app and README to make the synthetic provenance explicit.
(DATA/'MARKET_DATA_NOTICE.txt').write_text(
    'PUBLIC DEMONSTRATION DATA ONLY. All daily stock and index prices in this folder are synthetic, generated deterministically for software demonstration. They are not actual exchange observations, not Yahoo Finance data, and must not be used for investment decisions.\n',
    encoding='utf-8')
print(f'Generated synthetic demo data: {n} business sessions; {len(all_ohlcv)} bank series.')
