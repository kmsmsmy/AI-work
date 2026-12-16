import argparse,hashlib,json,platform,zipfile
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--nested',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.source) as z: raw=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=raw[(raw['검증방식']=='조성+DOI 연결 분리')&(raw['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
X=pd.DataFrame([dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in d['조성키']]).fillna(0).sort_index(axis=1).to_numpy();assert X.shape==(449,52)
y=d['실제_log10'].to_numpy();folds=d['폴드'].to_numpy();comp=d['조성키'].to_numpy();doi=d['DOI'].fillna('').str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True).to_numpy()
with zipfile.ZipFile(a.nested) as z: old=pd.read_csv(z.open('nested_oof.csv'));groups=pd.read_csv(z.open('outer_fold_assignments.csv')).sort_values('row')
assert np.array_equal(groups.fold,folds) and np.array_equal(groups.row,d['원본행']);g=groups.group.to_numpy();assert len(set(g))==103
params=dict(n_estimators=300,min_samples_leaf=1,max_features=1.0,max_depth=None,random_state=42,n_jobs=1)
def predict(m,idx):
 v=np.array([t.predict(X[idx]) for t in m.estimators_]);return v.mean(0),v.std(0,ddof=0)
def overlap(idx,ref):return (1-np.abs(X[idx,None,:]-X[None,ref,:]).sum(2)/2).max(1).clip(0,1)
def check(i,j):
 assert not set(g[i])&set(g[j]) and not set(comp[i])&set(comp[j]) and not ((set(doi[i])&set(doi[j]))-{''})
full=[];interval=[];cal=[];members=[];thresholds=[]
with threadpool_limits(limits=1):
 for f in sorted(set(folds)):
  tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f);check(tr,va)
  m=ExtraTreesRegressor(**params).fit(X[tr],y[tr]);mu,s=predict(m,va);sim=overlap(va,tr)
  for i,pr,sd,ss in zip(va,mu,s,sim):full.append(dict(row=int(d['원본행'].iloc[i]),fold=f,group=g[i],actual=y[i],pred=pr,sd=sd,similarity=ss,error=abs(y[i]-pr)))
  gs=np.unique(g[tr]);rng=np.random.default_rng(np.random.SeedSequence([20261212,15,int(f)]));gs=rng.permutation(gs);nc=int(np.ceil(.3*len(gs)));ci=tr[np.isin(g[tr],gs[:nc])];ti=tr[np.isin(g[tr],gs[nc:])];check(ti,ci);check(ti,va);check(ci,va)
  for role,ids in [('fit',ti),('calibration',ci),('evaluation',va)]:members.extend(dict(fold=f,row=int(d['원본행'].iloc[i]),group=g[i],role=role) for i in ids)
  model=ExtraTreesRegressor(**params).fit(X[ti],y[ti]);cm,cs=predict(model,ci);vm,vs=predict(model,va);sim=overlap(va,ti)
  c=pd.DataFrame(dict(fold=f,row=d['원본행'].iloc[ci].to_numpy(),group=g[ci],actual=y[ci],pred=cm,sd=cs));c['error']=abs(c.actual-c.pred);c['scaled_error']=c.error/np.maximum(c.sd,.1);cal.extend(c.to_dict('records'))
  for method,col in [('constant','error'),('scaled','scaled_error')]:
   scores=np.sort(c.groupby('group')[col].max().to_numpy());assert len(scores)==nc
   for target in [.8,.9]:
    rank=int(np.ceil((nc+1)*target));q=scores[rank-1] if rank<=nc else np.inf
    half=np.full(len(va),q) if method=='constant' else q*np.maximum(vs,.1)
    thresholds.append(dict(fold=f,method=method,target=target,fit_n=len(ti),cal_n=len(ci),test_n=len(va),fit_groups=len(gs)-nc,cal_groups=nc,test_groups=len(set(g[va])),rank=rank,q=q))
    for i,pr,sd,ss,h in zip(va,vm,vs,sim,half):interval.append(dict(row=int(d['원본행'].iloc[i]),fold=f,group=g[i],method=method,target=target,actual=y[i],pred=pr,sd=sd,similarity=ss,error=abs(y[i]-pr),lo=pr-h,hi=pr+h,width=2*h,covered=bool(abs(y[i]-pr)<=h)))
  print('fold',f,'fit/cal/test',len(ti),len(ci),len(va),'cal groups',nc,flush=True)
f=pd.DataFrame(full);v=pd.DataFrame(interval);c=pd.DataFrame(cal);t=pd.DataFrame(thresholds);m=pd.DataFrame(members)
prior=old[(old.model=='ET')&(old['mode']=='fixed')].sort_values('row');ff=f.sort_values('row');assert np.array_equal(prior.row,ff.row);diff=np.max(abs(prior.pred_log10.to_numpy()-ff.pred.to_numpy()));assert diff<1e-10
f['sd_quartile']=pd.qcut(f.sd,4,labels=['Q1','Q2','Q3','Q4']);b=f.groupby('sd_quartile',observed=True).agg(n=('error','size'),sd_min=('sd','min'),sd_max=('sd','max'),MAE=('error','mean')).reset_index()
s=[]
for (method,target),r in v.groupby(['method','target']):
 assert len(r)==449 and r.group.nunique()==103
 s.append(dict(method=method,target=target,record_coverage=r.covered.mean(),group_coverage=r.groupby('group').covered.all().mean(),mean_width=r.width.mean(),median_width=r.width.median(),MAE=r.error.mean(),covered_n=r.covered.sum(),covered_groups=r.groupby('group').covered.all().sum()))
s=pd.DataFrame(s);meta=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),nested_sha256=hashlib.sha256(a.nested.read_bytes()).hexdigest(),params=params,full_fixed_max_difference=float(diff),full_MAE=float(f.error.mean()),rho_sd_error=float(spearmanr(f.sd,f.error).statistic),rho_sd_similarity=float(spearmanr(f.sd,f.similarity).statistic),raw_1sd_coverage=float((f.error<=f.sd).mean()),raw_2sd_coverage=float((f.error<=2*f.sd).mean()),fit_count=10,calibration_seed='SeedSequence([20261212,15,fold]); ceil(0.3*training_groups)',scale_floor=.1,targets=[.8,.9])
for name,df in [('full_oof',f),('sd_quartiles',b),('interval_oof',v),('calibration_records',c),('thresholds',t),('membership',m),('interval_summary',s)]:df.to_csv(a.out/(name+'.csv'),index=False)
(a.out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2));print(b.to_string(index=False));print(s.to_string(index=False));print(t.to_string(index=False))
