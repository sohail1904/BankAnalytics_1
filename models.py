import numpy as np
import pandas as pd

def frontier(returns, rf=.06):
    returns=returns[['DHANBANK','CUB']].dropna()
    if len(returns)<2: raise ValueError('Select at least two common daily returns.')
    mu=returns.mean().to_numpy()*252
    cov=returns.cov().to_numpy()*252
    w=np.linspace(0,1,101); weights=np.column_stack([w,1-w]); ret=weights@mu
    vol=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',weights,cov,weights),0))
    sharpe=np.divide(ret-rf,vol,out=np.full_like(ret,np.nan),where=vol>0)
    return pd.DataFrame({'DHANBANK weight':w,'CUB weight':1-w,'Annual return':ret,'Volatility':vol,'Sharpe':sharpe})

def equity_curve(net, initial):
    return initial*(1+net.dropna()).cumprod()
