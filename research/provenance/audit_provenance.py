"""Verify preserved development reference against saved OOF and structural subset; no model fitting."""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();r=args.root;out=args.out;out.mkdir(parents=True,exist_ok=True)
    def raw(z,n):
        with zipfile.ZipFile(r/z) as f:return f.read(n)
    def frame(z,n):return pd.read_csv(io.BytesIO(raw(z,n)),dtype={'ID':str})
    v16='SSE_AI_Lab_v16_data_audit_results(2).zip';v14='SSE_AI_Lab_v14_CV_results(2).zip';v28='SSE_AI_Lab_v28_structure_model_results(2).zip'
    reference=raw(v16,'SSE_v16_existing_OBELiX_reference.csv');a=frame(v16,'SSE_v16_existing_OBELiX_reference.csv');o=frame(v14,'SSE_v14_oof_predictions.csv');s=frame(v28,'SSE_v28_structure_screened_171.csv');meta=json.loads(raw(v28,'SSE_v28_model_metadata.json'));ext=raw(v16,'ionic_conductivity_database_original.csv')
    norm=lambda x:x.fillna('').astype(str).str.strip().str.lower().str.replace(r'^(https?://(dx\.)?doi\.org/|doi:\s*)','',regex=True)
    checks=[]
    def check(name,ok,detail):checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=str(detail)))
    check('development row count and ID uniqueness',len(a)==449 and a.ID.nunique()==449,f'{len(a)} rows; {a.ID.nunique()} IDs')
    y=a['Ionic conductivity (S cm-1)'].astype(float);check('positive finite target',np.isfinite(y).all() and y.gt(0).all(),len(y))
    matches=[]
    for (split,model),g in o.groupby(['검증방식','모델코드']):
        g=g.sort_values('원본행').reset_index(drop=True);check(f'{split}/{model} row mapping',g['원본행'].tolist()==list(range(449)),len(g))
        formula=a['Reduced Composition'].fillna('').eq(g['화학식'].fillna(''));doi=norm(a.DOI).eq(norm(g.DOI));family=a.Family.fillna('').eq(g['소재계열'].fillna(''));delta=np.abs(np.log10(y)-g['실제_log10'])
        check(f'{split}/{model} formula/DOI/family/log target',formula.all() and doi.all() and family.all() and delta.max()<1e-12,f'{formula.sum()}/{doi.sum()}/{family.sum()} matches; max log difference={delta.max():.3g}')
        if split=='조성 분리' and model=='A':matches=pd.DataFrame({'row':g['원본행'],'ID':a.ID,'formula_match':formula,'DOI_match':doi,'family_match':family,'abs_log_target_difference':delta})
    check('structure subset ID mapping',len(s)==171 and s.ID.nunique()==171 and s.ID.isin(a.ID).all(),len(s));x=a.set_index('ID').loc[s.ID].reset_index();
    cols=['Reduced Composition','DOI','Ionic conductivity (S cm-1)','a','b','c','alpha','beta','gamma','Z','Space group #','Checked','Cif ID','close match','close match DOI'];sm=[]
    for c in cols:
        if pd.api.types.is_numeric_dtype(s[c]) and pd.api.types.is_numeric_dtype(x[c]):ok=np.isclose(x[c],s[c],rtol=1e-12,atol=0,equal_nan=True)
        else:ok=x[c].fillna('').astype(str).eq(s[c].fillna('').astype(str)).to_numpy()
        check('structure subset '+c,ok.all(),f'{ok.sum()}/171');sm.append({'field':c,'matching_rows':int(ok.sum()),'total':171})
    total=a['IC (Total)'].notna();bulk=a['IC (Bulk)'].notna();tt=np.isclose(y[total],a.loc[total,'IC (Total)'],rtol=1e-12,atol=0);bb=np.isclose(y[bulk&~total],a.loc[bulk&~total,'IC (Bulk)'],rtol=1e-12,atol=0);check('total-column target match',tt.all(),f'{tt.sum()}/{total.sum()}');check('bulk-only target match',bb.all(),f'{bb.sum()}/{(bulk&~total).sum()}')
    check('external original MD5',hashlib.md5(ext).hexdigest()=='d1fcf7c9a7694c8f466932721b76b168',hashlib.md5(ext).hexdigest())
    refhash=hashlib.sha256(reference).hexdigest();summary={'reference_rows':len(a),'reference_sha256':refhash,'v28_recorded_input_sha256':meta['dataset_sha256'],'same_input_bytes_as_v28':refhash==meta['dataset_sha256'],'both_total_bulk':int((total&bulk).sum()),'total_only':int((total&~bulk).sum()),'bulk_only':int((bulk&~total).sum()),'neither':int((~total&~bulk).sum()),'total_target_matches':int(tt.sum()),'bulk_only_target_matches':int(bb.sum()),'external_md5':hashlib.md5(ext).hexdigest(),'external_sha256':hashlib.sha256(ext).hexdigest(),'checks':len(checks),'failures':sum(c['status']=='FAIL' for c in checks),'scope':'Preserved derived reference, not official raw 478 rows or original input-byte equivalence. No external test approval.'}
    pd.DataFrame(checks).to_csv(out/'provenance_checks.csv',index=False,encoding='utf-8-sig');matches.to_csv(out/'development_row_crosswalk.csv',index=False,encoding='utf-8-sig');pd.DataFrame(sm).to_csv(out/'structure_field_checks.csv',index=False,encoding='utf-8-sig');(out/'provenance_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2));assert not summary['failures']
if __name__=='__main__':main()
