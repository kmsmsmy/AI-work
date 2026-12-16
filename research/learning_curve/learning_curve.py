import argparse, hashlib, json, platform, zipfile
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--nested',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.source) as z: raw=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=raw[(raw['검증방식']=='조성+DOI 연결 분리')&(raw['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
X=pd.DataFrame([dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in d['조성키']]).fillna(0).sort_index(axis=1).to_numpy();assert X.shape==(449,52) and np.allclose(X.sum(axis=1),1,atol=1e-8,rtol=0)
y=d['실제_log10'].to_numpy(); folds=d['폴드'].to_numpy(); comp=d['조성키'].to_numpy(); doi=d['DOI'].fillna('').str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True).to_numpy()
with zipfile.ZipFile(a.nested) as z: old=pd.read_csv(z.open('nested_oof.csv')); groups=pd.read_csv(z.open('outer_fold_assignments.csv')).sort_values('row')
assert np.array_equal(groups.fold,folds) and np.array_equal(groups.row,d['원본행']);g=groups.group.to_numpy();assert len(set(g))==103
params=dict(n_estimators=300,min_samples_leaf=1,max_features=1.0,max_depth=None,random_state=42,n_jobs=1)
fractions=[.2,.4,.6,.8,1.]; repeats=5
rows=[]; scores=[]; memberships=[]; fit_count=0
with threadpool_limits(limits=1):
 for f in sorted(set(folds)):
  tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f); gs=np.unique(g[tr]); cache={}
  for r in range(repeats):
   order=np.random.default_rng(np.random.SeedSequence([20261212,int(f),r])).permutation(gs)
   for frac in fractions:
    k=int(np.ceil(frac*len(gs))); chosen=order[:k]; tt=tr[np.isin(g[tr],chosen)]
    assert not set(comp[tt])&set(comp[va]) and not ((set(doi[tt])&set(doi[va]))-{''}) and not set(g[tt])&set(g[va])
    if frac==1 and frac in cache: trainpred,pred=cache[frac]
    else:
     m=ExtraTreesRegressor(**params).fit(X[tt],y[tt]); trainpred=m.predict(X[tt]); pred=m.predict(X[va]); fit_count+=1
     if frac==1:cache[frac]=(trainpred,pred)
    base=np.median(y[tt]); ta=np.abs(y[tt]-trainpred); err=np.abs(y[va]-pred)
    scores.append(dict(fold=f,repeat=r,fraction=frac,groups=k,total_train_groups=len(gs),train_n=len(tt),validation_n=len(va),train_MAE=ta.mean(),val_MAE=err.mean(),baseline_MAE=np.abs(y[va]-base).mean(),train_SAE=ta.sum(),val_SAE=err.sum(),baseline_SAE=np.abs(y[va]-base).sum()))
    memberships.extend(dict(fold=f,repeat=r,fraction=frac,group=int(x)) for x in chosen)
    rows.extend(dict(fold=f,repeat=r,fraction=frac,row=int(i),actual_log10=y[i],pred_log10=q,abs_error=abs(y[i]-q),baseline_pred=base) for i,q in zip(va,pred))
  print('fold',f,'done',flush=True)
s=pd.DataFrame(scores); o=pd.DataFrame(rows); m=pd.DataFrame(memberships)
prior=old[(old.model=='ET')&(old['mode']=='fixed')].sort_values('row'); full=o[(o.fraction==1)&(o['repeat']==0)].sort_values('row'); assert np.array_equal(prior.row,full.row); diff=float(np.max(np.abs(prior.pred_log10.to_numpy()-full.pred_log10.to_numpy()))); assert diff<1e-10
reps=[]
for (f,r),v in s.groupby(['fraction','repeat']):
 assert v.validation_n.sum()==449
 reps.append(dict(fraction=f,repeat=r,train_MAE=v.train_SAE.sum()/v.train_n.sum(),val_MAE=v.val_SAE.sum()/449,baseline_MAE=v.baseline_SAE.sum()/449,mean_train_n=v.train_n.mean(),min_train_n=v.train_n.min(),max_train_n=v.train_n.max()))
r=pd.DataFrame(reps); summ=r.groupby('fraction').agg(train_MAE=('train_MAE','mean'),train_SD=('train_MAE','std'),val_MAE=('val_MAE','mean'),val_SD=('val_MAE','std'),baseline_MAE=('baseline_MAE','mean'),baseline_SD=('baseline_MAE','std'),mean_train_n=('mean_train_n','mean'),min_train_n=('min_train_n','min'),max_train_n=('max_train_n','max')).reset_index()
for name,frame in [('learning_oof',o),('learning_fold_scores',s),('learning_membership',m),('learning_repeat_scores',r),('learning_summary',summ)]:frame.to_csv(a.out/(name+'.csv'),index=False)
meta=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),nested_sha256=hashlib.sha256(a.nested.read_bytes()).hexdigest(),params=params,fractions=fractions,repeats=repeats,fit_count=fit_count,full_fixed_max_difference=diff,seed='SeedSequence([20261212,fold,repeat]); nested group prefixes; ceil(fraction*group count)',groups=103)
(a.out/'metadata.json').write_text(json.dumps(meta,indent=2));print(summ.to_string(index=False));print(meta)
