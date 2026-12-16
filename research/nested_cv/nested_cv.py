import argparse, hashlib, json, platform, zipfile, itertools
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('nested_results')); a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.source) as z: raw=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=raw[(raw['검증방식']=='조성+DOI 연결 분리')&(raw['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
assert len(d)==449 and d['원본행'].tolist()==list(range(449))
X=pd.DataFrame([dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in d['조성키']]).fillna(0).sort_index(axis=1).to_numpy();assert X.shape==(449,52) and np.allclose(X.sum(axis=1),1,rtol=0,atol=1e-8)
y=d['실제_log10'].to_numpy(); folds=d['폴드'].to_numpy(); comp=d['조성키'].to_numpy(); doi=d['DOI'].fillna('').str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True).to_numpy()
parent=list(range(len(d)))
def root(i):
 while parent[i]!=i:
  parent[i]=parent[parent[i]];i=parent[i]
 return i
for keys in (comp,doi):
 seen={}
 for i,k in enumerate(keys):
  if not k:continue
  if k in seen:parent[root(i)]=root(seen[k])
  else:seen[k]=i
g=np.array([root(i) for i in range(len(d))]);assert len(set(g))==103 and max(np.unique(g,return_counts=True)[1])==107

def check(tr,va):
 assert not set(tr)&set(va) and not set(g[tr])&set(g[va]) and not set(comp[tr])&set(comp[va]) and not ((set(doi[tr])&set(doi[va]))-{''})
treegrid=[dict(n_estimators=n,min_samples_leaf=l,max_features=f,max_depth=None) for n,l,f in itertools.product([100,300],[1,3],[0.5,1.0])]+[dict(n_estimators=300,min_samples_leaf=1,max_features=1.0,max_depth=k) for k in [8,16]]
fixed=dict(n_estimators=300,min_samples_leaf=1,max_features=1.0,max_depth=None)
grids={'ET':treegrid,'RF':treegrid,'Ridge':[{'alpha':x} for x in [.01,.1,1.,10.,100.,1000.]]}
def model(name,params):
 if name=='Ridge':return make_pipeline(StandardScaler(),Ridge(**params))
 if name=='Median':return DummyRegressor(strategy='median')
 return (ExtraTreesRegressor if name=='ET' else RandomForestRegressor)(**params,random_state=42,n_jobs=1)
rows=[];search=[];selected=[];assign=[]
with threadpool_limits(limits=1):
 for fold in sorted(set(folds)):
  tr=np.flatnonzero(folds!=fold);va=np.flatnonzero(folds==fold);check(tr,va)
  inner=[]
  for k,(it,iv) in enumerate(GroupKFold(n_splits=3).split(X[tr],y[tr],g[tr]),1):
   tt,vv=tr[it],tr[iv];check(tt,vv);assert not set(va)&(set(tt)|set(vv));inner.append((tt,vv))
   assign.extend(dict(outer_fold=int(fold),inner_fold=k,row=int(i),group=int(g[i])) for i in vv)
  for name,grid in grids.items():
   scores=[]
   for idx,params in enumerate(grid):
    loss=[]
    for tt,vv in inner:
     m=model(name,params).fit(X[tt],y[tt]);loss.extend(abs(y[vv]-m.predict(X[vv])))
    score=float(np.mean(loss));scores.append(score);search.append(dict(outer_fold=int(fold),model=name,candidate=idx,params=json.dumps(params),inner_pooled_MAE=score))
   win=int(np.argmin(scores));params=grid[win];selected.append(dict(outer_fold=int(fold),model=name,params=json.dumps(params),inner_pooled_MAE=scores[win],train_n=len(tr),validation_n=len(va),inner_validation_sizes='/'.join(str(len(v)) for _,v in inner)))
   for mode,ps in [('fixed',{'alpha':1.} if name=='Ridge' else fixed),('nested',params)]:
    pred=model(name,ps).fit(X[tr],y[tr]).predict(X[va]);rows.extend(dict(row=int(i),fold=int(fold),model=name,mode=mode,group=int(g[i]),actual_log10=y[i],pred_log10=q,abs_error=abs(y[i]-q)) for i,q in zip(va,pred))
  pred=model('Median',{}).fit(X[tr],y[tr]).predict(X[va]);rows.extend(dict(row=int(i),fold=int(fold),model='Median',mode='fixed',group=int(g[i]),actual_log10=y[i],pred_log10=q,abs_error=abs(y[i]-q)) for i,q in zip(va,pred))
  print('Completed outer fold',fold,flush=True)
f=pd.DataFrame(rows);s=[]
for (name,mode),x in f.groupby(['model','mode'],sort=False):
 assert len(x)==449 and x.row.nunique()==449
 s.append(dict(model=name,mode=mode,MAE=x.abs_error.mean(),RMSE=mean_squared_error(x.actual_log10,x.pred_log10)**.5,R2=r2_score(x.actual_log10,x.pred_log10),within10=(x.abs_error<=1).mean(),fold_MAE_SD=x.groupby('fold').abs_error.mean().std()))
for name,df in [('nested_oof',f),('nested_summary',pd.DataFrame(s)),('inner_search',pd.DataFrame(search)),('selected_params',pd.DataFrame(selected)),('inner_fold_assignments',pd.DataFrame(assign)),('outer_fold_assignments',pd.DataFrame({'row':d['원본행'],'fold':folds,'group':g})),('outer_fold_scores',f.groupby(['model','mode','fold']).abs_error.agg(['size','mean']).reset_index())]:df.to_csv(a.out/(name+'.csv'),index=False)
(a.out/'metadata.json').write_text(json.dumps(dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),outer='archived strict 5 folds',inner='3-fold GroupKFold per outer train',group_count=103,selection='minimum pooled inner MAE; first candidate breaks ties',grids=grids,seed=42),indent=2))
print(pd.DataFrame(s).to_string(index=False));print(pd.DataFrame(selected).to_string(index=False))
