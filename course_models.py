"""Classroom-aligned stock direction and portfolio diagnostics."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV,TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,confusion_matrix,f1_score,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; D=P/'data'; F=P/'figures'; F.mkdir(exist_ok=True)
def read(n):return pd.read_csv(D/f'{n}.csv')
def save(n,a):pd.DataFrame(a).to_csv(D/f'course_{n}.csv',index=False)
def entropy(y):
 p=np.bincount(np.asarray(y,dtype=int),minlength=2)/len(y);p=p[p>0];return float(-sum(p*np.log2(p)))
def chi(groups,y):
 t=np.array([np.bincount(y[g],minlength=2) for g in groups]);t=t[:,t.sum(0)>0]
 if min(t.shape)<2:return 0.,1.
 a,p,_,_=chi2_contingency(t,correction=False);return float(a),float(p)
class Chaid:
 def fit(self,X,y):
  self.X=np.asarray(X);self.y=np.asarray(y,dtype=int);self.cols=list(X.columns);self.nodes=[];self.merges=[];self.splits=[];self.build(np.arange(len(y)),0);return self
 def build(self,idx,depth):
  i=len(self.nodes);node={'Node':i,'Depth':depth,'N':len(idx),'Positive':int(self.y[idx].sum()),'Probability':float(self.y[idx].mean()),'Feature':'Leaf','Bounds':[],'Children':[],'Adjusted p':np.nan};self.nodes.append(node)
  if depth>=3 or len(idx)<60 or len(np.unique(self.y[idx]))<2:return i
  candidates=[]
  for j,col in enumerate(self.cols):
   x=self.X[idx,j];cuts=list(np.unique(np.quantile(x,[.25,.5,.75])));cuts=[v for v in cuts if min(x)<v<max(x)]; groups=[idx[np.searchsorted(cuts,x,side='left')==k] for k in range(len(cuts)+1)]
   if len(groups)<2 or min(map(len,groups))==0:continue
   initial=len(groups)
   while len(groups)>1:
    ps=[chi(groups[k:k+2],self.y)[1] for k in range(len(groups)-1)]; small=[k for k in range(len(ps)) if min(len(groups[k]),len(groups[k+1]))<20];k=max(small or range(len(ps)),key=lambda k:ps[k]);
    if not small and ps[k]<=.05:break
    self.merges.append({'Node':i,'Feature':col,'Removed boundary':cuts[k],'Pair p':ps[k],'Reason':'Small category' if small else 'Similar class distribution'});groups[k]=np.r_[groups[k],groups[k+1]];groups.pop(k+1);cuts.pop(k)
   if len(groups)<2:continue
   stat,p=chi(groups,self.y);adj=min(1.,p*len(self.cols)*2**(initial-1));self.splits.append({'Node':i,'Feature':col,'Chi square':stat,'Raw p':p,'Adjusted p':adj,'Groups':len(groups)});candidates.append((adj,j,cuts,groups))
  if candidates:
   adj,j,cuts,groups=min(candidates,key=lambda a:a[0]);
   if adj<.05:
    node.update({'Feature':self.cols[j],'Bounds':cuts,'Adjusted p':adj});node['Children']=[self.build(g,depth+1) for g in groups]
  return i
 def predict(self,X):
  out=[]
  for _,r in X.iterrows():
   n=self.nodes[0]
   while n['Children']:n=self.nodes[n['Children'][np.searchsorted(n['Bounds'],r[n['Feature']],side='left')]]
   out.append(n['Probability'])
  return np.array(out)
def main():
 f=read('ml_features');cols=[c for c in f if c not in ['Bank','Date','target']];outputs={k:[] for k in ['metrics','vif','coefficients','logodds','candidate_splits','entropy_nodes','chaid_nodes','chaid_merges','chaid_splits','predictions','distribution','random_weights','frontier']}
 for bank,g in f.groupby('Bank'):
  g=g.sort_values('Date');n=len(g);a=int(.7*n);b=int(.85*n);tr=g.iloc[:a-1];va=g.iloc[a:b-1];te=g.iloc[b:];X=tr[cols];y=tr.target;xt=te[cols];yv=va.target;yt=te.target
  z=StandardScaler().fit_transform(X)
  for j,c in enumerate(cols):
   t=z[:,j];other=np.delete(z,j,1);res=t-other@np.linalg.lstsq(other,t,rcond=None)[0];r2=1-(res@res)/(t@t);outputs['vif'].append({'Bank':bank,'Feature':c,'VIF':1/max(1-r2,1e-12),'Auxiliary R2':r2})
  configs=[('Logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)),{'logisticregression__C':[.01,.1,1,10]}),('Gini tree',DecisionTreeClassifier(random_state=42),{'max_depth':[2,3,5],'min_samples_leaf':[15,30]}),('Entropy tree',DecisionTreeClassifier(criterion='entropy',random_state=42),{'max_depth':[2,3,5],'min_samples_leaf':[15,30]}),('Random forest',RandomForestClassifier(random_state=42,n_jobs=1),{'n_estimators':[120,300,500],'max_depth':[3],'min_samples_leaf':[15]})]
  for name,est,grid in configs+[('CHAID-style',None,None)]:
   if est is None:
    m=Chaid().fit(X,y);pv=m.predict(va[cols]);pt=m.predict(xt);params='quartiles; alpha .05; min child 20; max depth 3; conservative multiplicity adjustment'
    for k,rows in [('chaid_nodes',m.nodes),('chaid_merges',m.merges),('chaid_splits',m.splits)]:outputs[k].extend(dict(Bank=bank,**r) for r in rows)
    fig,ax=plt.subplots(figsize=(12,4));ax.axis('off');levels={}
    for node in m.nodes:levels.setdefault(node['Depth'],[]).append(node)
    pos={node['Node']:((k+1)/(len(nodes)+1),1-(depth+.5)/(max(levels)+1)) for depth,nodes in levels.items() for k,node in enumerate(nodes)}
    for node in m.nodes:
     xx,yy=pos[node['Node']];ax.text(xx,yy,f"Node {node['Node']} | {node['Feature']}\nn={node['N']} | P(up)={node['Probability']:.2f}",ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round',fc='#e4eff5',ec='#53778a')); 
     for c in node['Children']:ax.annotate('',xy=pos[c],xytext=(xx,yy),arrowprops=dict(arrowstyle='->',color='#53778a'),zorder=0)
    ax.set_title(bank+' | CHAID-style tree (training nodes)');fig.tight_layout();fig.savefig(F/f'course_chaid_{bank}.png',dpi=130);plt.close(fig)
   else:
    gs=GridSearchCV(est,grid,cv=TimeSeriesSplit(n_splits=4,gap=1),scoring='roc_auc',n_jobs=1).fit(X,y);m=gs.best_estimator_;pv=m.predict_proba(va[cols])[:,1];pt=m.predict_proba(xt)[:,1];params=str(gs.best_params_)
   if name=='Logistic':
    scaler=m.named_steps['standardscaler'];lr=m.named_steps['logisticregression'];coef=lr.coef_[0];inter=lr.intercept_[0]
    for c,v,mean,sd in zip(cols,coef,scaler.mean_,scaler.scale_):outputs['coefficients'].append({'Bank':bank,'Feature':c,'Standardized coefficient':v,'Odds ratio per SD':np.exp(v),'Train mean':mean,'Train SD':sd,'Raw coefficient':v/sd})
    zz=scaler.transform(xt.iloc[[-1]])[0];eta=inter+zz@coef
    for c,raw,zv,v in zip(cols,xt.iloc[-1],zz,coef):outputs['logodds'].append({'Bank':bank,'Date':te.Date.iloc[-1],'Term':c,'Raw value':raw,'Standardized value':zv,'Coefficient':v,'Contribution':zv*v,'Total log odds':eta,'Odds':np.exp(eta),'Probability':pt[-1]})
    outputs['logodds'].append({'Bank':bank,'Date':te.Date.iloc[-1],'Term':'Intercept','Coefficient':inter,'Contribution':inter,'Total log odds':eta,'Odds':np.exp(eta),'Probability':pt[-1]})
   if name=='Entropy tree':
    path=m.decision_path(X).toarray();t=m.tree_
    for i in range(t.node_count):
     ix=path[:,i].astype(bool);yy=y.to_numpy()[ix];l,r=t.children_left[i],t.children_right[i];h=entropy(yy);gain=np.nan if l<0 else h-(t.n_node_samples[l]*t.impurity[l]+t.n_node_samples[r]*t.impurity[r])/len(yy);outputs['entropy_nodes'].append({'Bank':bank,'Node':i,'N':len(yy),'Positive probability':yy.mean(),'Entropy':h,'Information gain':gain,'Feature':cols[t.feature[i]] if l>=0 else 'Leaf','Threshold':t.threshold[i] if l>=0 else np.nan,'Left':l,'Right':r})
    fig,ax=plt.subplots(figsize=(17,8));plot_tree(m,feature_names=cols,class_names=['Non-positive','Positive'],filled=True,rounded=True,fontsize=7,ax=ax);fig.tight_layout();fig.savefig(F/f'course_entropy_{bank}.png',dpi=130);plt.close(fig)
   fp,tp,th=roc_curve(yv,pv);j=np.argmax(np.where(np.isfinite(th),tp-fp,-np.inf));cut=float(th[j])
   for typ,threshold in [('Fixed',x) for x in [.3,.4,.5,.6,.7]]+[('Validation Youden',cut)]:
    pred=pt>=threshold;tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel();outputs['metrics'].append({'Bank':bank,'Model':name,'Threshold type':typ,'Threshold':threshold,'Validation AUC':roc_auc_score(yv,pv),'Test AUC':roc_auc_score(yt,pt),'Accuracy':(tn+tp)/len(yt),'Sensitivity':tp/(tp+fn),'Specificity':tn/(tn+fp),'Precision':tp/max(1,tp+fp),'F1':f1_score(yt,pred,zero_division=0),'TN':tn,'FP':fp,'FN':fn,'TP':tp,'Train':len(tr),'Validation':len(va),'Test':len(te),'Parameters':params})
   outputs['predictions'].extend({'Bank':bank,'Model':name,'Date':d,'Actual':v,'Probability':p} for d,v,p in zip(te.Date,yt,pt))
  for c in cols:
   for threshold in np.unique(np.quantile(X[c],np.linspace(.1,.9,9))):
    mask=np.asarray(X[c]<=threshold);groups=[np.flatnonzero(mask),np.flatnonzero(~mask)]
    if min(map(len,groups))<15:continue
    h=entropy(y);left,right=[entropy(y.iloc[i]) for i in groups];stat,p=chi(groups,y.to_numpy());outputs['candidate_splits'].append({'Bank':bank,'Feature':c,'Threshold':threshold,'Parent entropy':h,'Left N':len(groups[0]),'Right N':len(groups[1]),'Left entropy':left,'Right entropy':right,'Information gain':h-(len(groups[0])*left+len(groups[1])*right)/len(y),'Chi square':stat,'p value':p})
 r=read('common_returns')[['DHANBANK','CUB','NIFTY']].dropna()
 for c in r:
  x=r[c];outputs['distribution'].append({'Security':c,'N':len(x),'Daily mean':x.mean(),'Daily SD':x.std(),'Variance':x.var(),'Skewness':x.skew(),'Excess kurtosis':x.kurt(),'Semi-deviation below mean':np.sqrt(np.mean(np.minimum(x-x.mean(),0)**2)),'Downside deviation below zero':np.sqrt(np.mean(np.minimum(x,0)**2))})
 mu=r.iloc[:,:2].mean().values*252;cov=r.iloc[:,:2].cov().values*252
 def alloc(w):
  ww=np.column_stack([w,1-w]);ret=ww@mu;vol=np.sqrt(np.einsum('ij,jk,ik->i',ww,cov,ww));return pd.DataFrame({'DHANBANK weight':w,'CUB weight':1-w,'Annual return':ret,'Volatility':vol,'Sharpe at 6%':(ret-.06)/vol})
 outputs['random_weights']=alloc(np.random.default_rng(42).dirichlet([1,1],2000)[:,0]);grid=alloc(np.linspace(0,1,1001));minw=grid.loc[grid.Volatility.idxmin(),'DHANBANK weight'];outputs['frontier']=grid[grid['DHANBANK weight'].ge(minw) if mu[0]>=mu[1] else grid['DHANBANK weight'].le(minw)]
 for k,v in outputs.items():save(k,v)
 print(pd.DataFrame(outputs['metrics']).query('`Threshold type` == "Fixed" and Threshold == 0.5')[['Bank','Model','Test AUC','Accuracy']].to_string(index=False))
if __name__=='__main__':main()
