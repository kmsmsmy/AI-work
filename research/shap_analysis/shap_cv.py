import argparse, hashlib, json, platform, zipfile
from pathlib import Path
import numpy as np, pandas as pd, sklearn, shap
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--nested',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.source) as z: raw=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=raw[(raw['검증방식']=='조성+DOI 연결 분리')&(raw['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
assert len(d)==449 and d['원본행'].tolist()==list(range(449))
X=pd.DataFrame([dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in d['조성키']]).fillna(0).sort_index(axis=1); assert X.shape==(449,52) and np.allclose(X.sum(axis=1),1,atol=1e-8,rtol=0)
y=d['실제_log10'].to_numpy(); folds=d['폴드'].to_numpy(); comp=d['조성키'].to_numpy(); doi=d['DOI'].fillna('').str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True).to_numpy()
with zipfile.ZipFile(a.nested) as z: selected=pd.read_csv(z.open('selected_params.csv')); old=pd.read_csv(z.open('nested_oof.csv')); groups=pd.read_csv(z.open('outer_fold_assignments.csv')).sort_values('row')
assert np.array_equal(groups.fold,folds) and np.array_equal(groups.row,d['원본행'])
g=groups.group.to_numpy(); assert len(set(g))==103
S=np.zeros(X.shape); pred=np.zeros(len(d)); base=pred.copy(); fold_info=[]
with threadpool_limits(limits=1):
 for fold in sorted(set(folds)):
  tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
  assert not set(comp[tr])&set(comp[va]) and not ((set(doi[tr])&set(doi[va]))-{''}) and not set(g[tr])&set(g[va])
  params=json.loads(selected.loc[(selected.outer_fold==fold)&(selected.model=='ET'),'params'].item())
  m=ExtraTreesRegressor(**params,random_state=42,n_jobs=1).fit(X.to_numpy()[tr],y[tr]);pred[va]=m.predict(X.to_numpy()[va])
  ex=shap.TreeExplainer(m,feature_perturbation='tree_path_dependent',model_output='raw',feature_names=list(X.columns))
  S[va]=ex.shap_values(X.to_numpy()[va],check_additivity=True);base[va]=float(np.asarray(ex.expected_value).item())
  diff=float(np.max(np.abs(base[va]+S[va].sum(axis=1)-pred[va])))
  fold_info.append(dict(fold=int(fold),train_n=len(tr),validation_n=len(va),base_value=base[va[0]],max_additivity_error=diff,params=json.dumps(params)))
  print('fold',fold,'additivity',diff,flush=True)
assert np.max(np.abs(base+S.sum(axis=1)-pred))<1e-6
prior=old[(old.model=='ET')&(old['mode']=='nested')].sort_values('row'); assert np.array_equal(prior.row,d['원본행']); assert np.allclose(prior.actual_log10,y,atol=1e-12,rtol=0)
reproduction=float(np.max(np.abs(prior.pred_log10-pred)))
assert reproduction<1e-10
info=pd.DataFrame({'row':d['원본행'],'fold':folds,'group':g,'formula':d['화학식'],'composition_key':comp,'family':d['소재계열'],'actual_log10':y,'pred_log10':pred,'base_value':base,'sum_shap':S.sum(axis=1)})
sv=pd.DataFrame(S,columns=X.columns); pd.concat([info,sv.add_prefix('SHAP_'),X.add_prefix('fraction_')],axis=1).to_csv(a.out/'SHAP_record_values.csv',index=False)
fm=sv.abs().groupby(folds).mean(); fm.index.name='fold';fm.to_csv(a.out/'SHAP_fold_importance.csv'); ranks=fm.rank(axis=1,ascending=False,method='average')
imp=pd.DataFrame({'element':X.columns,'mean_abs_SHAP':sv.abs().mean().values,'mean_signed_SHAP':sv.mean().values,'present_n':(X>0).sum().values,'fold_min':fm.min().values,'fold_max':fm.max().values,'fold_top5_n':(ranks<=5).sum().values}).sort_values('mean_abs_SHAP',ascending=False);imp['rank']=np.arange(1,53);imp.to_csv(a.out/'SHAP_feature_importance.csv',index=False)
family=sv.abs().groupby(d['소재계열']).mean();family.insert(0,'n',d['소재계열'].value_counts());family.to_csv(a.out/'SHAP_family_importance.csv')
pd.DataFrame(fold_info).to_csv(a.out/'SHAP_fold_checks.csv',index=False)
meta=dict(python=platform.python_version(),sklearn=sklearn.__version__,shap=shap.__version__,numpy=np.__version__,pandas=pd.__version__,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),nested_sha256=hashlib.sha256(a.nested.read_bytes()).hexdigest(),max_pred_difference=reproduction,max_additivity_error=float(np.max(np.abs(base+S.sum(axis=1)-pred))),MAE=mean_absolute_error(y,pred),RMSE=mean_squared_error(y,pred)**.5,R2=r2_score(y,pred),features=52,records=449,groups=103,mode='tree_path_dependent; exact TreeSHAP; held-out outer fold only',top5_share=float(imp.mean_abs_SHAP.head(5).sum()/imp.mean_abs_SHAP.sum()))
(a.out/'metadata.json').write_text(json.dumps(meta,indent=2));print(imp.head(15).to_string(index=False));print(meta);print(family.loc[family.n>=26, ['n']+imp.element.head(8).tolist()].to_string())
