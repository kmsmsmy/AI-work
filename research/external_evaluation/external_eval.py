import argparse,hashlib,json,platform,zipfile
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--nested',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
def parse(s):return {k:float(v) for k,v in (x.split(':') for x in s.split('|'))}
def normdoi(s):return s.fillna('').str.strip().str.lower().str.replace(r'^(https?://)?(dx\.)?doi\.org/','',regex=True)
def key6(x):return tuple(sorted((k,round(v,6)) for k,v in x.items() if round(v,6)>0))
with zipfile.ZipFile(a.source) as z: raw=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
d=raw[(raw['검증방식']=='조성+DOI 연결 분리')&(raw['모델코드']=='A')].sort_values('원본행').reset_index(drop=True);train_dict=[parse(s) for s in d['조성키']];Xdf=pd.DataFrame(train_dict).fillna(0).sort_index(axis=1);X=Xdf.to_numpy();y=d['실제_log10'].to_numpy();assert X.shape==(449,52)
with zipfile.ZipFile(a.nested) as z:gdf=pd.read_csv(z.open('outer_fold_assignments.csv')).sort_values('row');assert np.array_equal(gdf.row,d['원본행']);g=gdf.group.to_numpy();assert len(set(g))==103
with zipfile.ZipFile(a.audit) as z:
 e=pd.read_csv(z.open('SSE_v16_all_external_screened.csv')).sort_values('source_row').reset_index(drop=True);r=pd.read_csv(z.open('SSE_v16_existing_OBELiX_reference.csv'));rawbytes=z.read('ionic_conductivity_database_original.csv');o=pd.read_csv(z.open('ionic_conductivity_database_original.csv'),keep_default_na=False)
assert hashlib.md5(rawbytes).hexdigest()=='d1fcf7c9a7694c8f466932721b76b168';assert len(e)==len(o)==571 and len(r)==449;assert np.array_equal(e.source_row,np.arange(1,572));assert np.array_equal(e.formula_original,o.compound);assert np.allclose(e.conductivity_S_per_cm,o.conductivity_siemens_per_cm,rtol=1e-12,atol=0)
raw_doi=normdoi(o.conductivity_doi);raw_doi=raw_doi.where(~raw_doi.str.startswith('(no doi)'), '');assert np.array_equal(normdoi(e.doi),raw_doi);assert np.array_equal(e.icsd_id,o.icsd_collectioncode)
assert np.allclose(np.log10(e.conductivity_S_per_cm),e.log10_conductivity,rtol=1e-12,atol=1e-12)
assert set(normdoi(d.DOI))==set(normdoi(r.DOI));
train_keys=set(map(key6,train_dict));train_doi=set(normdoi(d.DOI))-{'','na','nan'};train_icsd=set(pd.to_numeric(r['ICSD ID'],errors='coerce').dropna().astype(int));elements=set(Xdf.columns)
e['temperature_K']=pd.to_numeric(o.lowest_extrapolation_temperature_K,errors='coerce');e['temperature_raw']=o.lowest_extrapolation_temperature_K;e['normalized_doi']=normdoi(e.doi);e['doi_valid']=e.normalized_doi.str.match(r'^10\.\d{4,9}/\S+$');e['known_icsd_overlap']=e.icsd_id.isin(train_icsd);e['recheck_doi_overlap']=e.normalized_doi.isin(train_doi);e['recheck_comp_overlap']=False;e['unsupported_elements']='';e['parse_valid']=False
parsed={}
for i,k in e.composition_key.items():
 if not isinstance(k,str):continue
 try:
  dd=parse(k);assert all(np.isfinite(v) and v>=0 for v in dd.values()) and abs(sum(dd.values())-1)<1e-4 and dd.get('Li',0)>0
 except Exception:continue
 parsed[i]=dd;e.loc[i,'parse_valid']=True;e.loc[i,'unsupported_elements']=';'.join(sorted(set(dd)-elements));e.loc[i,'recheck_comp_overlap']=key6(dd) in train_keys
# Prior audit flags retain protection even if rechecking with rounded values disagrees.
def classify(row):
 if not row.parse_valid:return 'invalid_formula'
 if not row.test_exclusion_verified:return 'official_metadata_unverified'
 if row.official_test_comp_overlap or row.official_test_DOI_overlap:return 'official_overlap'
 if row.same_composition_as_OBELiX or row.recheck_comp_overlap:return 'development_composition_overlap'
 if row.same_DOI_as_OBELiX or row.recheck_doi_overlap:return 'development_DOI_overlap'
 if row.known_icsd_overlap:return 'development_ICSD_overlap'
 if not row.doi_valid:return 'missing_or_invalid_DOI'
 if row.unsupported_elements:return 'unsupported_element'
 if pd.notna(row.temperature_K):return 'numeric_temperature_sensitivity'
 return 'na_temperature_primary'
e['eval_status']=e.apply(classify,axis=1);e['primary_source_verified']=False;e['conductivity_type']='unverified';e['direct_RT_measurement']='unverified'
# The external outcomes are never used for fit, tuning or calibration. Inputs reconstructed from audit's 6-decimal keys; no renormalization for model input (same convention as development). Normalize solely for similarity.
idx=e.index[e.eval_status.isin(['numeric_temperature_sensitivity','na_temperature_primary'])].to_numpy();assert len(idx)>0
Z=pd.DataFrame([parsed[i] for i in idx]).reindex(columns=Xdf.columns).fillna(0).to_numpy();assert Z.shape[1]==52
params=dict(n_estimators=300,min_samples_leaf=1,max_features=1.0,max_depth=None,random_state=42,n_jobs=1)
def predict(m,z):
 v=np.array([t.predict(z) for t in m.estimators_]);return v.mean(0),v.std(0,ddof=0)
def sim(z,x):
 z=z/z.sum(1,keepdims=True);x=x/x.sum(1,keepdims=True);return (1-np.abs(z[:,None,:]-x[None,:,:]).sum(2)/2).max(1).clip(0,1)
with threadpool_limits(limits=1):
 m=ExtraTreesRegressor(**params).fit(X,y);mu,sd=predict(m,Z)
 # fixed deterministic group split, same 30% scheme as 15th revision but across full development set
 gs=np.random.default_rng(np.random.SeedSequence([20261212,16])).permutation(np.unique(g));nc=int(np.ceil(.3*len(gs)));ci=np.flatnonzero(np.isin(g,gs[:nc]));ti=np.flatnonzero(~np.isin(g,gs[:nc]));assert not set(g[ci])&set(g[ti]);assert not set(d['조성키'].iloc[ci])&set(d['조성키'].iloc[ti]);assert not (set(normdoi(d.DOI.iloc[ci]))&set(normdoi(d.DOI.iloc[ti]))-{'','na','nan'})
 calmodel=ExtraTreesRegressor(**params).fit(X[ti],y[ti]);cm,cs=predict(calmodel,X[ci]);vm,vs=predict(calmodel,Z)
qrows=[];interval=[]
cal=pd.DataFrame(dict(row=d['원본행'].iloc[ci],group=g[ci],actual=y[ci],pred=cm,sd=cs));cal['error']=abs(cal.actual-cal.pred);cal['scaled_error']=cal.error/np.maximum(cal.sd,.1)
for method,col in [('constant','error'),('scaled','scaled_error')]:
 scores=np.sort(cal.groupby('group')[col].max().to_numpy());assert len(scores)==nc
 for target in [.8,.9]:
  rank=int(np.ceil((nc+1)*target));q=scores[rank-1] if rank<=nc else np.inf;half=np.full(len(Z),q) if method=='constant' else q*np.maximum(vs,.1)
  qrows.append(dict(method=method,target=target,rank=rank,q=q,fit_n=len(ti),cal_n=len(ci),fit_groups=len(set(g[ti])),cal_groups=nc))
  for j,i in enumerate(idx):interval.append(dict(source_row=int(e.source_row[i]),method=method,target=target,pred=vm[j],sd=vs[j],actual=e.log10_conductivity[i],lo=vm[j]-half[j],hi=vm[j]+half[j],width=2*half[j],covered=abs(e.log10_conductivity[i]-vm[j])<=half[j],eval_status=e.eval_status[i]))
res=e.loc[idx,['source_row','eval_status','composition_key','normalized_doi','icsd_id','temperature_K','log10_conductivity']].copy().rename(columns={'log10_conductivity':'actual'});res['pred']=mu;res['sd']=sd;res['similarity']=sim(Z,X);res['baseline']=np.median(y);res['error']=abs(res.actual-res.pred);res['group_DOI']=res.normalized_doi;res['group_comp']=res.composition_key
# Each external connected component groups composition and DOI; also ICSD for conservative coverage aggregation.
parent=list(range(len(res)))
def root(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
for col in ['group_DOI','group_comp','icsd_id']:
 seen={}
 for j,v in enumerate(res[col]):
  if v in seen:parent[root(j)]=root(seen[v])
  else:seen[v]=j
res['external_group']=[root(j) for j in range(len(res))]
metrics=[];bins=[];coverage=[];iv=pd.DataFrame(interval).merge(res[['source_row','external_group']],on='source_row',validate='many_to_one')
for name,rr in list(res.groupby('eval_status'))+[('all_eligible',res)]:
 for model,col in [('ET','pred'),('median','baseline')]:
  err=abs(rr.actual-rr[col]);metrics.append(dict(cohort=name,model=model,n=len(rr),comps=rr.composition_key.nunique(),doi=rr.normalized_doi.nunique(),groups=rr.external_group.nunique(),MAE=err.mean(),RMSE=np.sqrt(mean_squared_error(rr.actual,rr[col])),R2=r2_score(rr.actual,rr[col]),bias=(rr[col]-rr.actual).mean(),within10=(err<=1).mean(),composition_weighted_MAE=err.groupby(rr.composition_key).mean().mean(),doi_weighted_MAE=err.groupby(rr.normalized_doi).mean().mean(),rho_similarity_error=spearmanr(rr.similarity,err).statistic if model=='ET' else np.nan,rho_sd_error=spearmanr(rr.sd,err).statistic if model=='ET' else np.nan))
 for label,sel in [('below80',rr.similarity<.8),('80to90',(rr.similarity>=.8)&(rr.similarity<.9)),('90to95',(rr.similarity>=.9)&(rr.similarity<.95)),('95plus',rr.similarity>=.95)]:
  zz=rr[sel];bins.append(dict(cohort=name,bin=label,n=len(zz),MAE=zz.error.mean()))
 for (method,target),v in iv[iv.source_row.isin(rr.source_row)].groupby(['method','target']):
  coverage.append(dict(cohort=name,method=method,target=target,n=len(v),groups=v.external_group.nunique(),record_coverage=v.covered.mean(),group_coverage=v.groupby('external_group').covered.all().mean(),mean_width=v.width.mean(),MAE=abs(v.actual-v.pred).mean()))
status=e.groupby('eval_status').size().rename('n').reset_index();s=pd.DataFrame(metrics);b=pd.DataFrame(bins);c=pd.DataFrame(coverage);q=pd.DataFrame(qrows)
# Source-specific labels and raw values are preserved locally for audit; public redistribution not assumed.
for name,df in [('screening',e),('screening_counts',status),('external_predictions',res),('external_metrics',s),('similarity_bins',b),('interval_predictions',iv),('interval_summary',c),('calibration',cal),('thresholds',q),('development_membership',pd.DataFrame(dict(row=d['원본행'],group=g,role=np.where(np.isin(np.arange(len(d)),ci),'calibration','fit'))))]:df.to_csv(a.out/(name+'.csv'),index=False)
meta=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(a.audit.read_bytes()).hexdigest(),nested_sha256=hashlib.sha256(a.nested.read_bytes()).hexdigest(),raw_md5=hashlib.md5(rawbytes).hexdigest(),params=params,calibration_seed=[20261212,16],development_n=len(d),development_groups=len(set(g)),development_fit_n=len(ti),development_cal_n=len(ci),new_candidate_prior=int(e.screening_status.str.startswith('NEW').sum()),primary_verified_n=0,disclaimer='Retrospective cross-database evaluation only. Official protection flags inherited from saved audit; no individual source adjudication. Exact 6-decimal comparison plus saved flags and available development ICSD IDs. No external targets used for fit or calibration. External input from six-decimal audit keys, development input from nine-decimal OOF keys. No claim of fully independent prospectively locked evaluation.')
(a.out/'metadata.json').write_text(json.dumps(meta,indent=2));print(status.to_string(index=False));print(s.to_string(index=False));print(b.to_string(index=False));print(c.to_string(index=False));print(q.to_string(index=False));print(meta)
