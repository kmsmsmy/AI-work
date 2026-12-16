"""SSE-AI Lab: audit saved results, not model retraining. python verify_saved_results.py /path/to/archives"""
import sys, pathlib, zipfile, hashlib, json, io
import numpy as np, pandas as pd
from scipy.stats import spearmanr
root=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '.'); out=pathlib.Path(__file__).parent
names={'v14':'SSE_AI_Lab_v14_CV_results(2).zip','v28':'SSE_AI_Lab_v28_structure_model_results(2).zip','audit':'SSE_AI_Lab_v16_data_audit_results(2).zip','benchmark':'SSE_AI_Lab_추가모델_검증자료.zip','ad':'SSE_AI_Lab_AD분석_재현자료.zip','nested':'SSE_AI_Lab_중첩검증_재현자료.zip','shap':'SSE_AI_Lab_SHAP분석_재현자료.zip','learning':'SSE_AI_Lab_학습곡선_재현자료.zip','uq':'SSE_AI_Lab_불확실성분석_재현자료.zip','external':'SSE_AI_Lab_외부평가_재현자료.zip','review':'SSE_AI_Lab_18차_외부출처검토자료.zip'}
files={k:root/v for k,v in names.items()}; hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
z={k:zipfile.ZipFile(p) for k,p in files.items()}; checks=[]; metrics=[]
def check(label, ok, detail=''):
 checks.append(dict(check=label,status='PASS' if bool(ok) else 'FAIL',detail=str(detail)))
def df(k,n): return pd.read_csv(io.BytesIO(z[k].read(n)))
def same(label,a,b,tol=1e-9):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);delta=np.max(np.abs(a-b));check(label,a.shape==b.shape and np.allclose(a,b,rtol=0,atol=tol),f'max_abs_difference={delta:.3g}')
def calc(y,p):
 y=np.asarray(y);p=np.asarray(p);e=y-p
 return np.array([np.mean(abs(e)),np.sqrt(np.mean(e**2)),1-np.sum(e**2)/np.sum((y-y.mean())**2)])
for k,f in files.items(): check(k+' archive CRC',z[k].testzip() is None)
for k in ('benchmark','ad','nested','shap','learning','uq','external'):
 m=json.loads(z[k].read('metadata.json')); key=next(s for s in ('source_sha256','source_zip_sha256','sha256') if s in m);check(k+' source SHA256',m[key]==hashes['v14']);
 if 'nested_sha256' in m: check(k+' nested SHA256',m['nested_sha256']==hashes['nested'])
 if 'audit_sha256' in m: check(k+' audit SHA256',m['audit_sha256']==hashes['audit'])
check('external source CSV MD5',hashlib.md5(z['audit'].read('ionic_conductivity_database_original.csv')).hexdigest()=='d1fcf7c9a7694c8f466932721b76b168')
# all 36 original performance measures, summary file has MAE/R2 only; RMSE newly recalculated
v14=df('v14','SSE_v14_oof_predictions.csv'); v28=df('v28','SSE_v28_screened_oof.csv')
for k,data,keys,summfile,mcol,rcol,n,expected_rmse in [
 ('v14',v14,['검증방식','모델코드'],'SSE_v14_cv_summary.csv','전체OOF_MAE_log10','전체OOF_R2',449,None),
 ('v28',v28,['검증방식','모델'],'SSE_v28_screened_cv_summary.csv','OOF_MAE_log10','OOF_R2',171,None)]:
 summ=df(k,summfile)
 for vals,g in data.groupby(keys,sort=False):
  r=summ
  for col,val in zip(keys,vals):r=r[r[col]==val]
  a=calc(g['실제_log10'],g['예측_log10']);same(k+str(vals)+' MAE/R2',a[[0,2]],r[[mcol,rcol]].iloc[0]);check(k+str(vals)+' row uniqueness',len(g)==n and g['원본행'].nunique()==n)
  metrics.append([k,*map(str,vals),len(g),*a])
for k,src,summfile,keys in [('benchmark','benchmark_oof.csv','benchmark_summary.csv',['split','model']),('nested','nested_oof.csv','nested_summary.csv',['model','mode'])]:
 d=df(k,src);s=df(k,summfile)
 for vals,g in d.groupby(keys,sort=False):
  r=s
  for col,val in zip(keys,vals):r=r[r[col]==val]
  a=calc(g.actual_log10,g.pred_log10);same(k+str(vals)+' MAE/RMSE/R2',a,r[['MAE','RMSE','R2']].iloc[0]);check(k+str(vals)+' row uniqueness',len(g)==449 and g.row.nunique()==449);metrics.append([k,*map(str,vals),len(g),*a])
# group separation in original saved A records
for split,g in v14[v14['모델코드']=='A'].groupby('검증방식'):
 for fold,test in g.groupby('폴드'):
  tr=g[g['폴드']!=fold];check(f'{split} fold {fold} composition disjoint',not set(test['조성키'])&set(tr['조성키']))
  if 'DOI' in split:
   def norm(s):return set(s.dropna().astype(str).str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True))-{'','nan'}
   check(f'{split} fold {fold} DOI disjoint',not norm(test.DOI)&norm(tr.DOI))
ad=df('ad','AD_record_results.csv');a=ad.groupby(['검증방식','모델코드','유사도구간'],sort=False)['절대오차_log10'].agg(['mean','size']).reset_index();b=df('ad','AD_bin_summary.csv');a=a.merge(b,on=['검증방식','모델코드','유사도구간']);same('AD 24 bin MAE',a['mean'],a.MAE);same('AD bin counts',a['size'],a['기록수']);check('AD nearest neighbor outside fold',(ad['폴드']!=ad['최근접_학습폴드']).all())
s=df('shap','SHAP_record_values.csv');cols=[c for c in s if c.startswith('SHAP_')];im=df('shap','SHAP_feature_importance.csv').set_index('element');same('SHAP 52 mean absolute contributions',s[cols].abs().mean().values,im.loc[[c[5:] for c in cols],'mean_abs_SHAP'].values);same('SHAP additive reconstruction',s.base_value+s[cols].sum(axis=1),s.pred_log10,1e-8);n=df('nested','nested_oof.csv');n=n[(n.model=='ET')&(n['mode']=='nested')].set_index('row');same('SHAP vs nested ET prediction',s.set_index('row').pred_log10,n.loc[s.row,'pred_log10'])
l=df('learning','learning_oof.csv');a=l.groupby(['fraction','repeat']).abs_error.mean().groupby('fraction').agg(['mean','std']);b=df('learning','learning_summary.csv').set_index('fraction');same('learning validation mean',a['mean'],b.val_MAE);same('learning validation SD',a['std'],b.val_SD)
full=df('uq','full_oof.csv');print('UQ rank correlation',spearmanr(full.sd,full.error).statistic)
def intervals(k,filename,sumfile,groupcol,cohortcol=None):
 d=df(k,filename);s=df(k,sumfile)
 for _,r in s.iterrows():
  g=d[(d.method==r.method)&(d.target==r.target)];
  if cohortcol and r.cohort!='all_eligible':g=g[g[cohortcol]==r.cohort]
  covered=(g.actual>=g.lo)&(g.actual<=g.hi);same(k+' '+str(r.get('cohort','internal'))+' '+r.method+' '+str(r.target)+' interval', [covered.mean(),covered.groupby(g[groupcol]).all().mean(),(g.hi-g.lo).mean()],[r.record_coverage,r.group_coverage,r.mean_width]);check(k+' interval recorded coverage flags',np.array_equal(covered.values,g.covered.astype(bool).values))
intervals('uq','interval_oof.csv','interval_summary.csv','group');intervals('external','interval_predictions.csv','interval_summary.csv','external_group','eval_status')
e=df('external','external_predictions.csv');s=df('external','external_metrics.csv')
for _,r in s.iterrows():
 g=e if r.cohort=='all_eligible' else e[e.eval_status==r.cohort];a=calc(g.actual,g.pred if r.model=='ET' else g.baseline);same('external '+r.cohort+' '+r.model,a,r[['MAE','RMSE','R2']]);metrics.append(['external',r.cohort,r.model,len(g),*a])
sc=df('external','screening.csv');cnt=df('external','screening_counts.csv').set_index('eval_status');same('external screening counts',sc.eval_status.value_counts().reindex(cnt.index),cnt.n);check('external records',len(sc)==571 and e.source_row.nunique()==209)
r=df('review','record_review_209_v18.csv');d=df('review','DOI_review_status_121_v18.csv');check('review record correspondence',set(r.source_row)==set(e.source_row) and len(r)==209);check('review DOI counts',len(d)==121 and d.n.sum()==209 and r.normalized_doi.nunique()==121);check('strict external approvals zero',not r.strict_external_approved.astype(bool).any())
# original filenames and hashes for local traceability
pd.DataFrame([{'role':k,'filename':names[k],'bytes':files[k].stat().st_size,'sha256':hashes[k]} for k in files]).to_csv(out/'archive_manifest.csv',index=False)
pd.DataFrame(metrics,columns=['analysis','condition','model','n','MAE','RMSE','R2']).to_csv(out/'recalculated_metrics.csv',index=False)
pd.DataFrame(checks).to_csv(out/'verification_checks.csv',index=False)
print(pd.DataFrame(checks).status.value_counts());print(pd.DataFrame(checks).query('status!="PASS"').to_string(index=False))
