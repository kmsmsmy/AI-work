from pathlib import Path
import numpy as np, pandas as pd, zipfile, hashlib, re, json
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
src=next(ROOT.parent.glob('SSE_AI_Lab_v14_CV_results*.zip'))
with zipfile.ZipFile(src) as z: d=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=d[d['검증방식'].eq('조성+DOI 연결 분리')].copy()
a=d[d['모델코드'].eq('A')].sort_values('원본행').reset_index(drop=True)
assert len(a)==449 and a['원본행'].is_unique
parent=list(range(len(a)))
def root(i):
 while parent[i]!=i:
  parent[i]=parent[parent[i]];i=parent[i]
 return i
for col in ['조성키','DOI']:
 seen={}
 for i,x in enumerate(a[col]):
  if pd.isna(x):continue
  x=str(x).strip().lower() if col=='DOI' else str(x)
  if col=='DOI':x=re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)','',x).strip()
  if not x:continue
  if x in seen:parent[root(i)]=root(seen[x])
  else:seen[x]=i
roots=[root(i) for i in range(len(a))]; ids={r:i+1 for i,r in enumerate(sorted(set(roots)))}
a['group']=[ids[r] for r in roots]; assert a.group.nunique()==103 and a.groupby('group')['폴드'].nunique().max()==1
models=['A','B','C','BASE']
for m in models:
 b=d[d['모델코드'].eq(m)].sort_values('원본행').reset_index(drop=True)
 assert np.array_equal(a['원본행'],b['원본행']) and np.allclose(a['실제_log10'],b['실제_log10']) and np.array_equal(a['폴드'],b['폴드'])
 a[m]=abs(b['실제_log10']-b['예측_log10'])
 a['pred_'+m]=b['예측_log10']
g=a.groupby('group').agg(n=('원본행','size'),fold=('폴드','first'),**{m:(m,'sum') for m in models})
assert g.n.max()==107
for m in models:g[m+'_mean']=g[m]/g.n
big=g.n.idxmax(); print('largest',g.loc[big].to_dict())
summ=[]
for m in models:summ.append([m,a[m].mean(),g[m+'_mean'].mean(),a.loc[a.group.ne(big),m].mean(),g.loc[big,m+'_mean']])
s=pd.DataFrame(summ,columns=['model','record_mae','equal_group_mae','without_largest_group_mae','largest_group_mae']);print(s.to_string(index=False))
rng=np.random.default_rng(20261220); inds=rng.integers(0,len(g),(10000,len(g))); n=g.n.to_numpy()[inds].sum(axis=1); boot=g[models].to_numpy()[inds].sum(axis=1)/n[:,None]
rows=[]
for m in ['B','C','BASE']:
 v=boot[:,models.index(m)]-boot[:,0];rows.append([m+'-A',a[m].mean()-a.A.mean(),*np.quantile(v,[.025,.5,.975]),(v>0).mean()])
r=pd.DataFrame(rows,columns=['comparison','observed_delta','p025','p50','p975','fraction_positive']);print(r.to_string(index=False))
# Ranking is exploratory: within each fold, use composition-level median actual and predicted log values, avoiding repeated records.
rs=[]
for fold,f in a.groupby('폴드'):
 c=f.groupby('조성키')[['실제_log10','pred_A','pred_B','pred_C']].median();
 for m in ['A','B','C']:
  k=int(np.ceil(len(c)*.1)); actual=c['실제_log10'].sort_values(ascending=False,kind='stable').head(k).index; pred=c['pred_'+m].sort_values(ascending=False,kind='stable').head(k).index
  rs.append([fold,m,len(c),k,spearmanr(c['실제_log10'],c['pred_'+m]).statistic,len(set(actual)&set(pred))])
rank=pd.DataFrame(rs,columns=['fold','model','n_compositions','top_k','spearman','top_k_overlap']);print(rank.to_string(index=False)); print(rank.groupby('model').agg({'spearman':'mean','top_k':'sum','top_k_overlap':'sum'}))
s.to_csv(ROOT/'group_weighted_metrics.csv',index=False);g.to_csv(ROOT/'group_scores.csv');r.to_csv(ROOT/'paired_group_resampling.csv',index=False);rank.to_csv(ROOT/'exploratory_ranking.csv',index=False);a[['원본행','폴드','group','조성키','DOI']].to_csv(ROOT/'group_membership.csv',index=False)
(ROOT/'manifest.json').write_text(json.dumps({'input':src.name,'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'seed':20261220,'resamples':10000,'numpy':np.__version__,'pandas':pd.__version__},indent=2),encoding='utf-8')
