from pathlib import Path
import ast, math
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,roc_curve,accuracy_score
from sklearn.base import clone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent/'data'; F=D.parent/'figures';F.mkdir(exist_ok=True)
B=['DHANBANK','CUB']; C=['r1','r5','r20','vol20','ma_gap','RSI14','macd_pct','volume_ratio','market','market5'];cost=.001;rf=.06
read=lambda n:pd.read_csv(D/(n+'.csv'))
def save(n,x):pd.DataFrame(x).to_csv(D/(n+'.csv'),index=False)
def stats(r):
 r=pd.Series(r);e=(1+r).cumprod();v=r.std()*252**.5;d=np.sqrt(np.mean(np.minimum(r-rf/252,0)**2)*252);q=r.quantile(.05);return {'Days':len(r),'Return':e.iloc[-1]-1,'Annual mean':r.mean()*252,'Volatility':v,'Sharpe':(r.mean()*252-rf)/v if v else np.nan,'Sortino':(r.mean()*252-rf)/d if d else np.nan,'Drawdown':(e/e.cummax().clip(lower=1)-1).min(),'VaR95':-q,'CVaR95':-r[r<=q].mean(),'Parametric VaR95':-(r.mean()+norm.ppf(.05)*r.std())}
def simulate(r,capital=100000,days=252,n=10000):return capital*np.cumprod(1+np.random.default_rng(42).choice(np.asarray(r),size=(n,days)),axis=1)
def run():
 f=read('ml_features');tune=read('ml_tuning');preds=read('ml_predictions');tech=read('technical_extended');p=read('daily_prices').set_index('Date');r=read('common_returns').set_index('Date').dropna();out={k:[] for k in ['advanced_trading','advanced_ledger','ensemble_metrics','walk_forward','shapley','tree_info','garch_summary','garch_curve','adaptive_regime','risk_metrics','monte_carlo','mc_curve','stress_tests','rebalancing','rebalancing_curve','bank_scores','anomalies']}
 for bank in B:
  z=f[f.Bank==bank].sort_values('Date');t=tune[tune.Bank==bank];a=t.iloc[0];tr=z[z.Date<=a['Train end']];va=z[z.Date.between(a['Validation start'],a['Validation end'])];te=z[z.Date>=a['Test start']];models={};vs=[];ts=[]
  for name,model in [('Logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500))),('Decision tree',DecisionTreeClassifier(random_state=42)),('Random forest',RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=1))]:
   model.set_params(**ast.literal_eval(t[t.Model==name].Parameters.iloc[0]));model.fit(tr[C],tr.target);models[name]=model;vs.append(model.predict_proba(va[C])[:,1]);ts.append(model.predict_proba(te[C])[:,1]);
   if name=='Decision tree':
    fig,ax=plt.subplots(figsize=(16,8));plot_tree(model,feature_names=C,class_names=['Non-positive','Positive'],filled=True,rounded=True,fontsize=9,ax=ax);fig.tight_layout();fig.savefig(F/f'tree_{bank}.png',dpi=150);plt.close(fig);out['tree_info'].append({'Bank':bank,'Depth':model.get_depth(),'Leaves':model.get_n_leaves(),'Root':C[model.tree_.feature[0]] if model.tree_.feature[0]>=0 else 'None','Threshold':model.tree_.threshold[0]})
  v=np.array(vs);u=np.array(ts);w=np.maximum([roc_auc_score(va.target,x)-.5 for x in v],0);w=w/w.sum() if w.sum() else np.ones(3)/3;pr=preds[(preds.Bank==bank)&(preds.Model=='Logistic')].sort_values('Date').reset_index(drop=True);assert list(te.Date)==list(pr.Date);rr=pr['Next return'].to_numpy();gap=pr.Date.ne(pr['Execution date'].shift()).to_numpy();strats={}
  for name,x,y in [(k,v[i],u[i]) for i,k in enumerate(models)]+[('Soft voting',v.mean(0),u.mean(0)),('Weighted voting',w@v,w@u),('Hard voting',(v>=.5).mean(0),(u>=.5).mean(0))]:
   fp,tp,th=roc_curve(va.target,x);cut=th[np.argmax(np.where(np.isfinite(th),tp-fp,-np.inf))] if name!='Hard voting' else 2/3;pos=(y>=cut).astype(int);strats[name]=pos;out['ensemble_metrics'].append({'Bank':bank,'Model':name,'Validation AUC':roc_auc_score(va.target,x),'Test AUC':roc_auc_score(te.target,y),'Accuracy':accuracy_score(te.target,pos),'Cutoff':cut})
  for name in ['Price26 confirmed','MA12/26 confirmed','Mean reversion']:
   q=tech[(tech.Bank==bank)&(tech.Strategy==name)].set_index('Date');strats[name]=q.Position.reindex(pr['Execution date']).fillna(0).to_numpy()
  # Traditional rules use known features at the signal close; held-out identical intervals.
  strats['MA26']=(te.ma_gap>0).to_numpy();strats['MACD']=(te.macd_pct>0).to_numpy();strats['RSI']=(te.RSI14<50).to_numpy();strats['Volume'] = ((te.volume_ratio>1)&(te.r1>0)).to_numpy()
  state=np.where(z.r1>.01,2,np.where(z.r1<-.01,0,1));counts=np.ones((3,3));last=None;adaptive={}
  for i,row in enumerate(z.itertuples()):
   s=state[i];date=row.Date;prob=counts[s]/counts[s].sum();reg=prob.argmax();adaptive[date]=int((reg==2 and row.ma_gap>0 and row.macd_pct>0) or (reg==1 and row.RSI14<35));
   if date in set(pr.Date):out['adaptive_regime'].append({'Bank':bank,'Date':date,'Bear':prob[0],'Sideways':prob[1],'Bull':prob[2],'Position':adaptive[date]})
   if last is not None and (pd.Timestamp(date)-pd.Timestamp(last[1])).days<=4:counts[last[0],s]+=1
   last=(s,date)
  strats['Adaptive regime']=np.array([adaptive[d] for d in pr.Date]);strats['Hybrid technical + voting']=strats['Weighted voting']*(te.ma_gap.to_numpy()>0)*(te.macd_pct.to_numpy()>0);strats['Buy hold']=np.ones(len(rr));strats['Cash']=np.zeros(len(rr))
  for name,pos in strats.items():
   pos=np.asarray(pos,dtype=float);prev=np.r_[0,pos[:-1]];turn=np.where(gap,pos+prev,abs(pos-prev));turn[-1]+=pos[-1];net=pos*rr-cost*turn;out['advanced_trading'].append({'Bank':bank,'Strategy':name,**stats(net),'Turnover':turn.sum()});eq=(1+net).cumprod()
   for i in range(len(rr)):out['advanced_ledger'].append({'Bank':bank,'Strategy':name,'Signal date':pr.Date.iloc[i],'Date':pr['Execution date'].iloc[i],'Position':pos[i],'Gross return':pos[i]*rr[i],'Turnover':turn[i],'Net return':net[i],'Equity':eq[i]})
  # fixed candidate settings; expanding validation blocks, all after original training period
  for end in [int(len(z)*x) for x in [.75,.85,.925]]:
   aa=z.iloc[:end-1];bb=z.iloc[end:min(end+int(.075*len(z)),len(z))]
   for name,m in models.items():
    mm=clone(m).fit(aa[C],aa.target);pro=mm.predict_proba(bb[C])[:,1];out['walk_forward'].append({'Bank':bank,'Model':name,'Train end':aa.Date.iloc[-1],'Test start':bb.Date.iloc[0],'Test end':bb.Date.iloc[-1],'AUC':roc_auc_score(bb.target,pro),'Accuracy':accuracy_score(bb.target,pro>=.5)})
  # exact baseline-dependent Shapley attribution, not population SHAP
  x=te[C].iloc[-1].to_numpy();base=tr[C].median().to_numpy();n=len(C);mask=np.array([[bool(j&(1<<i)) for i in range(n)] for j in range(1<<n)]);values=models['Random forest'].predict_proba(pd.DataFrame(np.where(mask,x,base),columns=C))[:,1]
  for i,c in enumerate(C):
   val=sum((values[j|(1<<i)]-values[j])/(n*math.comb(n-1,int(mask[j].sum()))) for j in range(1<<n) if not mask[j,i]);out['shapley'].append({'Bank':bank,'Feature':c,'Contribution':val,'Baseline probability':values[0],'Prediction probability':values[-1],'Date':te.Date.iloc[-1]})
  # GARCH(1,1) Gaussian QML on most recent uninterrupted price segment
  px=p[bank];rt=px.pct_change(fill_method=None);seg=px.isna().cumsum();recent=rt.dropna().groupby(seg).get_group(seg[rt.last_valid_index()]);x=recent.to_numpy()*100;x-=x.mean();v0=x.var()
  def calc(par):
   o,a,b=par;h=np.empty(len(x));h[0]=v0
   for j in range(1,len(x)):h[j]=o+a*x[j-1]**2+b*h[j-1]
   return h
  def loss(par):
   h=calc(par);return .5*np.sum(np.log(h)+x*x/h)
  fit=minimize(loss,[v0*.05,.08,.87],bounds=[(1e-8,v0*10),(0,.999),(0,.999)],constraints=[{'type':'ineq','fun':lambda q:.999-q[1]-q[2]}],method='SLSQP');o,a,b=fit.x;h=calc(fit.x);out['garch_summary'].append({'Bank':bank,'Omega':o,'Alpha':a,'Beta':b,'Persistence':a+b,'Forecast annual volatility':np.sqrt(o+a*x[-1]**2+b*h[-1])*252**.5/100,'Converged':fit.success,'Observations':len(x)});out['garch_curve'].extend({'Bank':bank,'Date':dt,'Volatility':vv} for dt,vv in zip(recent.index,np.sqrt(h)*252**.5/100))
  model=IsolationForest(contamination=.05,random_state=42).fit(tr[C]);flag=model.predict(te[C]);out['anomalies'].extend({'Bank':bank,'Date':dt,'Score':s,'Flag':int(k==-1)} for dt,s,k in zip(te.Date,-model.decision_function(te[C]),flag))
 # long-only portfolio
 returns=r[B];grid=np.linspace(0,1,1001);A=np.c_[grid,1-grid];cov=returns.cov();minw=A[np.einsum('ij,jk,ik->i',A,cov,A).argmin()];port=returns@minw
 for name,ser in [(k,r[k]) for k in B]+[('Minimum risk',port),('NIFTY',r.NIFTY)]:
  beta=ser.cov(r.NIFTY)/r.NIFTY.var();out['risk_metrics'].append({'Asset':name,**stats(ser),'Beta':beta,'Alpha':252*(ser.mean()-rf/252-beta*(r.NIFTY.mean()-rf/252))})
 paths=simulate(port);end=paths[:,-1];out['monte_carlo'].append({'Dhanlaxmi weight':minw[0],'City Union weight':minw[1],'P5':np.quantile(end,.05),'Median':np.median(end),'P95':np.quantile(end,.95),'Loss probability':np.mean(end<100000),'Target 15% probability':np.mean(end>=115000),'MC one-day VaR95':-np.quantile(np.random.default_rng(42).choice(port,10000),.05)})
 out['mc_curve']=[{'Session':i+1,'P5':np.quantile(paths[:,i],.05),'Median':np.median(paths[:,i]),'P95':np.quantile(paths[:,i],.95)} for i in range(252)]
 for shock in [-.1,-.2,-.3,.1]:out['stress_tests'].append({'Scenario':'Market beta shock','Shock':shock,'Portfolio return':out['risk_metrics'][2]['Beta']*shock})
 for shock in [-.1,-.2,-.3]:out['stress_tests'].append({'Scenario':'Direct bank shock','Shock':shock,'Portfolio return':shock})
 for freq in ['Static','Monthly','Quarterly','Annual']:
  cur=np.array([.5,.5]);prev=None;net=[]
  for i in range(252,len(returns)):
   dt=pd.Timestamp(returns.index[i]);key={'Static':0,'Monthly':dt.to_period('M'),'Quarterly':dt.to_period('Q'),'Annual':dt.year}[freq];turn=0
   if key!=prev:
    cv=returns.iloc[i-252:i].cov();new=np.array([.5,.5]) if freq=='Static' else A[np.einsum('ij,jk,ik->i',A,cv,A).argmin()];turn=abs(cur-new).sum();cur=new;prev=key
   rr=returns.iloc[i].to_numpy();ret=cur@rr;v=(1-cost*turn)*(1+ret)-1;net.append(v);out['rebalancing_curve'].append({'Frequency':freq,'Date':dt,'Dhanlaxmi weight':cur[0],'Net return':v,'Turnover':turn});cur=cur*(1+rr)/(1+ret)
  out['rebalancing'].append({'Frequency':freq,**stats(net)})
 d=read('as-is_summary');weights={'CRAR':.2,'GNPA':.125,'NNPA':.125,'ROA':.1,'ROE':.1,'Cost income':.15,'Deposit CAGR':.05,'Advance CAGR':.05,'FY26 volatility':.1};rank=pd.DataFrame({c:d[c].rank(pct=True,ascending=c not in ['GNPA','NNPA','Cost income','FY26 volatility'])*100 for c in weights});score=sum(rank[c]*w for c,w in weights.items());out['bank_scores']=d[['Bank']].assign(Score=score).join(rank).to_dict('records')
 for k,v in out.items():save(k,v)
 print('Completed',len(out),'datasets')
if __name__=='__main__':run()
