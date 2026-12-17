from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,roc_auc_score,roc_curve,accuracy_score,precision_score,recall_score,f1_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit,GridSearchCV
from scipy.optimize import linprog
D=Path(__file__).parent/'data'
def read(n):return pd.read_csv(D/(n+'.csv'))
def save(n,d):d.to_csv(D/(n+'.csv'),index=False)
def goal(r,target=.15,risk=.35,priority='Risk first',weight=.5):
    w=np.linspace(0,1,1001); mu=r[['DHANBANK','CUB']].mean()*252; cov=r[['DHANBANK','CUB']].cov()*252; a=np.c_[w,1-w]; ret=a@mu; vol=np.sqrt(np.einsum('ij,jk,ik->i',a,cov,a)); x=pd.DataFrame({'Dhanlaxmi':w,'City Union':1-w,'Return':ret,'Volatility':vol,'Return shortfall':np.maximum(target-ret,0),'Risk excess':np.maximum(vol-risk,0)}); x['Weighted deviation']=weight*x['Return shortfall']+(1-weight)*x['Risk excess']; keys={'Risk first':['Risk excess','Return shortfall','Volatility'],'Return first':['Return shortfall','Risk excess','Volatility'],'Weighted':['Weighted deviation','Volatility']}[priority]; return x.sort_values(keys).iloc[0],x

def perf(r):
    eq=(1+r).cumprod(); vol=r.std()*np.sqrt(252); dd=eq/eq.cummax().clip(lower=1)-1;return {'Return':eq.iloc[-1]-1,'Volatility':vol,'Sharpe':(r.mean()*252-.06)/vol if vol else np.nan,'Drawdown':dd.min()}

def run():
 p=read('daily_prices').set_index('Date');p.index=pd.to_datetime(p.index);p=p.sort_index(); m=p.NIFTY.pct_change(fill_method=None); allmetrics=[]; preds=[]; rocs=[]; gains=[]; thresholds=[]; importances=[]; rules=[]; transitions=[]; trading=[]; ledgers=[]; reg=[]; events=[]; features=[]; tuning=[]; states=[]; eda=[]; curves=[]; positions={}; mlpositions={};
 for bank in ['DHANBANK','CUB']:
  s=read(bank.lower()+'_signals').set_index('Date');s.index=pd.to_datetime(s.index);s=s.reindex(p.index); seg=s.Close.isna().cumsum(); frames=[]
  for _,z in s.dropna(subset=['Close']).groupby(seg):
   z=z.copy();c=z.Close;v=z.Volume;z['MA12']=c.rolling(12).mean();z['MA26']=c.rolling(26).mean();delta=c.diff();g=delta.clip(lower=0).ewm(com=13,min_periods=14).mean();l=-delta.clip(upper=0).ewm(com=13,min_periods=14).mean();z['RSI14']=100-100/(1+g/l);z['MACD']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean();z['Signal line']=z.MACD.ewm(span=9,adjust=False).mean();z['Volume MA20']=v.rolling(20).mean();z['r1']=c.pct_change();z['r5']=c.pct_change(5);z['r20']=c.pct_change(20);z['vol20']=z.r1.rolling(20).std();z['ma_gap']=c/z.MA26-1;z['macd_pct']=(z.MACD-z['Signal line'])/c;z['volume_ratio']=v/z['Volume MA20'];z['market']=m.reindex(z.index);z['market5']=p.NIFTY.pct_change(5).reindex(z.index);z['next_return']=z.r1.shift(-1);z['next_date']=z.index.to_series().shift(-1);z['target']=(z.next_return>0).astype(int);z['zscore']=(c-c.rolling(20).mean())/c.rolling(20).std();z['segment']=int(seg.loc[z.index[0]]);frames.append(z)
  z=pd.concat(frames); cols=['r1','r5','r20','vol20','ma_gap','RSI14','macd_pct','volume_ratio','market','market5']; f=z.dropna(subset=cols+['next_return']).replace([np.inf,-np.inf],np.nan).dropna(subset=cols); n=len(f); a=int(.7*n);b=int(.85*n);tr=f.iloc[:a-1];va=f.iloc[a:b-1];te=f.iloc[b:]; X=tr[cols]; y=tr.target; xv=va[cols];xt=te[cols]; yt=te.target; print(bank,len(tr),len(va),len(te),flush=True)
  for label,est,grid in [('Logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)),{'logisticregression__C':[.01,.1,1,10]}),('Decision tree',DecisionTreeClassifier(random_state=42),{'max_depth':[2,3,5],'min_samples_leaf':[15,30]}),('Random forest',RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=1),{'max_depth':[3,5,8],'min_samples_leaf':[10,25],'max_features':['sqrt']})]:
   gs=GridSearchCV(est,grid,cv=TimeSeriesSplit(n_splits=4,gap=1),scoring='roc_auc',n_jobs=1);gs.fit(X,y); model=gs.best_estimator_; pv=model.predict_proba(xv)[:,1]; pt=model.predict_proba(xt)[:,1]; vf,vt,th=roc_curve(va.target,pv); valid=np.isfinite(th); j=np.argmax(np.where(valid,vt-vf,-np.inf)); cutoff=float(th[j]); pred=(pt>=cutoff).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel(); auc=roc_auc_score(yt,pt); vacc=roc_auc_score(va.target,pv);allmetrics.append({'Bank':bank,'Model':label,'Train':len(tr),'Validation':len(va),'Test':len(te),'Train positive rate':y.mean(),'Test positive rate':yt.mean(),'Validation AUC':vacc,'CV AUC':gs.best_score_,'Cutoff':cutoff,'Validation Youden':vt[j]-vf[j],'Accuracy':accuracy_score(yt,pred),'Sensitivity':recall_score(yt,pred,zero_division=0),'Specificity':tn/(tn+fp),'Precision':precision_score(yt,pred,zero_division=0),'F1':f1_score(yt,pred,zero_division=0),'AUC':auc,'TN':tn,'FP':fp,'FN':fn,'TP':tp,'Majority baseline':max(yt.mean(),1-yt.mean())}); tuning.append({'Bank':bank,'Model':label,'Parameters':str(gs.best_params_),'Train start':str(tr.index[0].date()),'Train end':str(tr.index[-1].date()),'Validation start':str(va.index[0].date()),'Validation end':str(va.index[-1].date()),'Test start':str(te.index[0].date()),'Test end':str(te.index[-1].date())});
   for date,actual,prob,pr,rr,nd in zip(te.index,yt,pt,pred,te.next_return,te.next_date):preds.append({'Bank':bank,'Model':label,'Date':date,'Actual':actual,'Probability':prob,'Predicted':pr,'Next return':rr,'Execution date':nd})
   ff,tt,_=roc_curve(yt,pt);rocs.extend({'Bank':bank,'Model':label,'FPR':i,'TPR':j} for i,j in zip(ff,tt));thresholds.extend({'Bank':bank,'Model':label,'Threshold':i,'Youden':j-k,'Sensitivity':j,'Specificity':1-k} for i,j,k in zip(th[valid],vt[valid],vf[valid])); order=np.argsort(-pt); yy=np.asarray(yt)[order];cum=np.cumsum(yy); gains.extend({'Bank':bank,'Model':label,'Fraction':i/len(yy),'Gain':cum[i-1]/cum[-1],'Lift':cum[i-1]/cum[-1]/(i/len(yy))} for i in range(1,len(yy)+1)); imp=permutation_importance(model,xt,yt,scoring='roc_auc',n_repeats=5,random_state=42);importances.extend({'Bank':bank,'Model':label,'Feature':col,'Importance':val} for col,val in zip(cols,imp.importances_mean));
   if label=='Decision tree':rules.append({'Bank':bank,'Rules':export_text(model,feature_names=cols)})
  features.append(f[cols+['target']].assign(Bank=bank,Date=f.index));
  for c in cols:eda.append({'Bank':bank,'Feature':c,'Mean':f[c].mean(),'Std':f[c].std(),'Median':f[c].median(),'Target correlation':f[c].corr(f.target)})
  state=pd.Series(np.where(z.r1>.01,'Bull',np.where(z.r1<-.01,'Bear','Sideways')),index=z.index).where(z.r1.notna()); order=['Bear','Sideways','Bull']; prev=state.shift(); valid=z.segment.eq(z.segment.shift()) & state.notna() & prev.notna(); counts=pd.crosstab(prev[valid],state[valid]).reindex(index=order,columns=order,fill_value=0); trans=counts.div(counts.sum(axis=1),axis=0); transitions.extend({'Bank':bank,'From':i,'To':j,'Count':counts.loc[i,j],'Probability':trans.loc[i,j]} for i in order for j in order);states.append({'Bank':bank,'Latest state':state.dropna().iloc[-1],**{k:trans.loc[state.dropna().iloc[-1],k] for k in order}})
  # Classroom confirmation filters. Stateful long/cash, segment reset; close-to-close proxy.
  for strategy in ['Price26 confirmed','MA12/26 confirmed','Mean reversion']:
   chunks=[]
   for _,q in z.groupby('segment'):
    q=q.copy(); ratio=q.Close-q.MA26 if strategy=='Price26 confirmed' else q.MA12-q.MA26; factor=.8 if strategy=='Price26 confirmed' else .7; bull=(q.MACD>q['Signal line'])&(q.RSI14<70)&(q.volume_ratio>factor); bear=(q.MACD<q['Signal line'])&(q.RSI14>30)&(q.volume_ratio>factor); buy=(ratio>0)&(ratio.shift()<=0)&bull;sell=(ratio<0)&(ratio.shift()>=0)&bear
    if strategy=='Mean reversion':buy=q.zscore<-1;sell=q.zscore>=0
    signal=pd.Series(np.select([buy,sell],[1,-1],default=0),index=q.index);desired=signal.replace(0,np.nan).ffill().fillna(-1).eq(1).astype(int);pos=desired.shift(1,fill_value=0);turn=pos.diff().fillna(pos);ret=pos*q.r1.fillna(0)-.001*turn.abs();ret.iloc[-1]-=.001*pos.iloc[-1];q['Position']=pos;q['Signal']=signal;q['Net']=ret; chunks.append(q); 
    for date in q.index[turn.ne(0)]:ledgers.append({'Bank':bank,'Strategy':strategy,'Date':date,'Action':'BUY' if turn.loc[date]>0 else 'SELL','Price proxy':q.Close.shift().loc[date],'Signal date':q.index.to_series().shift().loc[date]})
   q=pd.concat(chunks);test=q.loc['2024-01-01':];trading.append({'Bank':bank,'Strategy':strategy,'Sample':'2024 onward','Days':len(test),**perf(test.Net)});curves.append(q[['Close','MA12','MA26','MACD','Signal line','RSI14','Volume','Volume MA20','Signal','Position','Net']].assign(Bank=bank,Strategy=strategy,Date=q.index));
   if strategy=='Mean reversion':positions[bank]=q.Net
  # Select model using validation AUC only, then trade held-out probabilities.
  mm=pd.DataFrame(allmetrics);best=mm[mm.Bank==bank].sort_values('Validation AUC',ascending=False).iloc[0].Model; pp=pd.DataFrame(preds);pp=pp[(pp.Bank==bank)&(pp.Model==best)].copy(); pos=pp.Predicted; changes=pos.diff().abs().fillna(pos); gap=pd.to_datetime(pp.Date).ne(pd.to_datetime(pp['Execution date']).shift());changes=changes.where(~gap,pos+pos.shift().fillna(0)); rr=pos*pp['Next return']-.001*changes;rr.iloc[-1]-=.001*pos.iloc[-1];trading.append({'Bank':bank,'Strategy':'ML: '+best,'Sample':'Held-out final 15%','Days':len(rr),**perf(rr)}); bench=pp['Next return'].copy();bench.iloc[0]-=.001;bench.iloc[-1]-=.001;trading.append({'Bank':bank,'Strategy':'Buy hold (ML sample)','Sample':'Held-out final 15%','Days':len(rr),**perf(bench)});mlpositions[bank]=rr
  # Geometric lag mean and diagnostic from existing fitted coefficient output.
  co=read('lag_coefficients');c=co[co.Bank==bank].set_index('Term').Coefficient;phi=c.get('own1',np.nan);betas=[c.get('market',0)]+[c.get('m'+str(i),0) for i in range(1,6)];reg.append({'Bank':bank,'Own lag lambda':phi,'Mean response lag (signed)':sum(i*v for i,v in enumerate(betas))/sum(betas)+phi/(1-phi),'Immediate market':betas[0],'Cumulative response':sum(betas)/(1-phi)})
 for name,rows in [('ml_metrics',allmetrics),('ml_predictions',preds),('ml_roc',rocs),('ml_gain',gains),('ml_thresholds',thresholds),('ml_importance',importances),('ml_rules',rules),('ml_tuning',tuning),('markov',transitions),('markov_latest',states),('extended_trading',trading),('trade_ledger',ledgers),('lag_extension',reg),('eda',eda)]:save(name,pd.DataFrame(rows))
 save('ml_features',pd.concat(features,ignore_index=True));save('technical_extended',pd.concat(curves,ignore_index=True));r=read('common_returns');goals=[]
 for mode in ['Risk first','Return first','Weighted']:
  q,_=goal(r,priority=mode);goals.append({'Mode':mode,**q.to_dict()})
 save('goal_results',pd.DataFrame(goals));q=pd.concat(positions,axis=1).dropna().loc['2024-01-01':];save('mean_reversion_portfolio',pd.DataFrame([{'Strategy':'50/50 mean reversion','Days':len(q),**perf(q.mean(axis=1))}]))
 # fixed calendar event windows; benchmark-adjusted descriptive returns, not causal.
 for name,date in [('Russia invasion of Ukraine','2022-02-24'),('RBI unscheduled rate hike','2022-05-04'),('India election results','2024-06-04'),('RBI repo cut','2025-02-07')]:
  idx=p.index.searchsorted(pd.Timestamp(date)); win=p.iloc[max(0,idx-1):idx+5];ret=win.pct_change(fill_method=None).iloc[1:];
  for bank in ['DHANBANK','CUB','MAHABANK','SOUTHBANK','KARURVYSYA','KTKBANK']:
   a=ret[[bank,'NIFTY']].dropna();events.append({'Event':name,'Date':date,'Bank':bank,'Observed days':len(a),'Stock return':(1+a[bank]).prod()-1 if len(a)==5 else np.nan,'Nifty return':(1+a.NIFTY).prod()-1 if len(a)==5 else np.nan,'Abnormal arithmetic sum':(a[bank]-a.NIFTY).sum() if len(a)==5 else np.nan})
 save('event_windows',pd.DataFrame(events)); print(pd.DataFrame(allmetrics)[['Bank','Model','AUC','Validation AUC','Accuracy']].to_string(index=False));print(pd.DataFrame(trading).to_string(index=False))
if __name__=='__main__':run()
