"""Saved prediction audit; no fitting. Run with Python 3, standard library only."""
import argparse, csv, io, zipfile
from collections import defaultdict
from statistics import mean
from pathlib import Path

def calculate(archive):
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(io.StringIO(z.read('external_predictions.csv').decode('utf-8-sig'))))
    assert len(rows)==209
    cohorts=defaultdict(list)
    for r in rows: cohorts[r['eval_status']].append(r)
    result=[]
    for cohort, records in sorted(cohorts.items()):
        for key in ['record','normalized_doi','external_group']:
            groups=defaultdict(list)
            for i,r in enumerate(records):
                groups[i if key=='record' else r[key]].append((abs(float(r['pred'])-float(r['actual'])),abs(float(r['baseline'])-float(r['actual']))))
            result.append(dict(cohort=cohort,weighting=key,n_units=len(groups),model_MAE=mean(mean(a for a,b in g) for g in groups.values()),baseline_MAE=mean(mean(b for a,b in g) for g in groups.values())))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,default=Path('external_weighting_recalculated.csv'));args=p.parse_args()
    result=calculate(args.archive)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print(f'Wrote {len(result)} rows to {args.output}')
