from pathlib import Path
import zipfile, hashlib, pandas as pd, numpy as np, argparse

def analyze(v14, external, output):
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(v14) as z: d=pd.read_csv(z.open('SSE_v14_oof_predictions.csv'))
    train=d[(d['모델코드']=='A') & (d['검증방식']=='조성+DOI 연결 분리')].sort_values('원본행')
    assert len(train)==449 and train['원본행'].is_unique
    y=train['실제_log10']; lo,hi=y.min(),y.max()
    with zipfile.ZipFile(external) as z: x=pd.read_csv(z.open('external_predictions.csv'))
    assert len(x)==209 and x.source_row.is_unique and np.allclose(x.error,abs(x.pred-x.actual))
    assert (x.pred>=lo-1e-10).all() and (x.pred<=hi+1e-10).all()
    x['signed_error']=x.pred-x.actual
    x['range_lower_bound']=np.maximum(lo-x.actual,0)+np.maximum(x.actual-hi,0)
    x['outside_training_target_range']=x.range_lower_bound>0
    x.to_csv(output/'external_shift_records.csv',index=False)
    rows=[]
    for name,g in x.groupby('eval_status'):
        b=g.signed_error; f=g.range_lower_bound
        rows.append(dict(cohort=name,n=len(g),actual_min=g.actual.min(),actual_median=g.actual.median(),actual_max=g.actual.max(),pred_min=g.pred.min(),pred_median=g.pred.median(),pred_max=g.pred.max(),mean_signed_error=b.mean(),overprediction_n=int((b>0).sum()),underprediction_n=int((b<0).sum()),below_train_min=int((g.actual<lo).sum()),above_train_max=int((g.actual>hi).sum()),MAE=abs(b).mean(),range_lower_bound_MAE=f.mean(),lower_bound_fraction=f.sum()/abs(b).sum(),train_min=lo,train_median=y.median(),train_max=hi))
    pd.DataFrame(rows).to_csv(output/'external_shift_summary.csv',index=False)
    (output/'input_hashes.txt').write_text('\n'.join(f'{p.name}: {hashlib.sha256(p.read_bytes()).hexdigest()}' for p in [v14,external]),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('v14',type=Path);p.add_argument('external',type=Path);p.add_argument('output',type=Path);a=p.parse_args();analyze(a.v14,a.external,a.output)
