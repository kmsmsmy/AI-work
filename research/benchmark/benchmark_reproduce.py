import pandas as pd, numpy as np, zipfile, sklearn, hashlib, json
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from threadpoolctl import threadpool_limits
from pathlib import Path
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True, help='Original v14 CV results ZIP')
parser.add_argument('--out', type=Path, default=Path('benchmark_results'))
args=parser.parse_args(); zp=args.source; out=args.out; out.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(zp)
d=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
methods=['조성 분리','조성+DOI 연결 분리']
base=d[(d['검증방식']==methods[0])&(d['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
assert len(base)==449 and list(base['원본행'])==list(range(449))
X=pd.DataFrame([dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in base['조성키']]).fillna(0).sort_index(axis=1)
assert X.shape==(449,52) and np.allclose(X.sum(axis=1),1,rtol=0,atol=1e-8)
y=base['실제_log10'].to_numpy(); rows=[]
with threadpool_limits(limits=1):
 for method in methods:
  p=d[(d['검증방식']==method)&(d['모델코드']=='A')].sort_values('원본행').reset_index(drop=True)
  assert p[['원본행','조성키','실제_log10','DOI']].equals(base[['원본행','조성키','실제_log10','DOI']])
  for fold in range(1,6):
   va=np.where(p['폴드'].to_numpy()==fold)[0]; tr=np.where(p['폴드'].to_numpy()!=fold)[0]
   assert not set(p.iloc[va]['조성키']) & set(p.iloc[tr]['조성키'])
   def doi(s): return set(s.dropna().str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True))-{''}
   if method==methods[1]: assert not doi(p.iloc[va]['DOI']) & doi(p.iloc[tr]['DOI'])
   models={'ET': ExtraTreesRegressor(n_estimators=300,random_state=42,n_jobs=2),'RF':RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=2),'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.0)),'Median':DummyRegressor(strategy='median')}
   for name,m in models.items():
    m.fit(X.iloc[tr],y[tr]); pred=m.predict(X.iloc[va]);
    for i,q in zip(va,pred): rows.append((method,fold,name,int(i),y[i],q,p.iloc[i]['조성키'],p.iloc[i]['소재계열']))
   print(method,fold,flush=True)
f=pd.DataFrame(rows,columns=['split','fold','model','row','actual_log10','pred_log10','composition_key','family']); f['abs_error']=(f.actual_log10-f.pred_log10).abs(); f.to_csv(out/'benchmark_oof.csv',index=False)
s=[]
for (method,model),p in f.groupby(['split','model'],sort=False):
 assert len(p)==449 and p.row.nunique()==449
 a=p.actual_log10; b=p.pred_log10; s.append([method,model,mean_absolute_error(a,b),mean_squared_error(a,b)**.5,r2_score(a,b),p.groupby('fold').abs_error.mean().std(),(p.abs_error<=1).mean()])
s=pd.DataFrame(s,columns=['split','model','MAE','RMSE','R2','fold_MAE_SD','within10']); s.to_csv(out/'benchmark_summary.csv',index=False); print(s.to_string(index=False))
for method in methods:
 p=f[(f.split==method)&(f.model=='ET')].sort_values('row'); q=d[(d['검증방식']==method)&(d['모델코드']=='A')].sort_values('원본행'); delta=p.pred_log10.to_numpy()-q['예측_log10'].to_numpy(); print('ET archived difference',method,abs(delta).mean(),abs(delta).max())
(out/'metadata.json').write_text(json.dumps({'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'source_zip':zp.name,'sha256':hashlib.sha256(zp.read_bytes()).hexdigest(),'feature_source':'9-decimal composition keys in archived OOF','split_source':'archived fold labels'},indent=2),encoding='utf-8')
