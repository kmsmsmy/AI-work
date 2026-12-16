from pathlib import Path
import zipfile, pandas as pd, numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import hashlib,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
P=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else P.parent/'SSE_AI_Lab_v14_CV_results(2).zip'
with zipfile.ZipFile(source) as z: raw=z.read('SSE_v14_oof_predictions.csv')
from io import BytesIO
f=pd.read_csv(BytesIO(raw))
f=f[f['모델코드'].isin(['A','B','C'])].copy()
methods=['조성 분리','조성+DOI 연결 분리']
allrows=[]
for method in methods:
    sub=f[f['검증방식']==method]
    a=sub[sub['모델코드']=='A'].sort_values('원본행').copy()
    assert len(a)==449 and a['원본행'].is_unique and a['조성키'].nunique()==362
    for m in ['B','C']:
        b=sub[sub['모델코드']==m].sort_values('원본행')
        assert a[['원본행','폴드','조성키','실제_log10']].reset_index(drop=True).equals(b[['원본행','폴드','조성키','실제_log10']].reset_index(drop=True))
    parsed=[dict((k,float(v)) for k,v in (s.split(':') for s in key.split('|'))) for key in a['조성키']]
    els=sorted(set().union(*(x.keys() for x in parsed))); assert len(els)==52
    x=np.array([[d.get(e,0.) for e in els] for d in parsed]); assert np.max(abs(x.sum(1)-1))<1e-7
    x/=x.sum(1,keepdims=True)
    fold=a['폴드'].to_numpy(); keys=a['조성키'].to_numpy(); nn=np.zeros(len(a),int); sim=np.zeros(len(a));
    for k in sorted(set(fold)):
        tr=np.where(fold!=k)[0]; te=np.where(fold==k)[0]
        assert not set(keys[tr])&set(keys[te]);
        if method==methods[1]:
            doi=a['DOI'].fillna('').astype(str).str.strip().str.lower().str.replace(r'^https?://(?:dx\.)?doi\.org/','',regex=True).to_numpy()
            assert not (set(doi[tr])&set(doi[te]))-{''}
        # Unique training compositions, deterministically retain lowest source row for ties.
        _,ii=np.unique(keys[tr],return_index=True); tr=np.sort(tr[ii]);
        ds=cdist(x[te],x[tr],metric='cityblock')/2
        idx=ds.argmin(1); nn[te]=tr[idx]; sim[te]=1-ds[np.arange(len(te)),idx]
    assert np.all(fold!=fold[nn]); assert np.all(sim<1-1e-12)
    base=a[['원본행','폴드','화학식','소재계열','조성키','DOI','실제_log10']].copy();base['검증방식']=method;base['최근접_유사도']=sim;base['최근접_학습행']=a['원본행'].to_numpy()[nn];base['최근접_학습화학식']=a['화학식'].to_numpy()[nn];base['최근접_학습폴드']=fold[nn];
    for m in ['A','B','C']:
        b=sub[sub['모델코드']==m].sort_values('원본행'); c=base.copy();c['모델코드']=m;c['예측_log10']=b['예측_log10'].to_numpy();c['절대오차_log10']=abs(c['예측_log10']-c['실제_log10']); allrows.append(c)
r=pd.concat(allrows,ignore_index=True)
# Fixed descriptive boundaries, not an error-optimized AD cutoff.
labels=['<80%','80–<90%','90–<95%','95–<100%']
r['유사도구간']=pd.cut(r['최근접_유사도'],[-np.inf,.8,.9,.95,1.00000001],right=False,labels=labels)
summary=[]; corr=[]
for (method,m),g in r.groupby(['검증방식','모델코드'],sort=False):
    cg=g.groupby('조성키',as_index=False).agg({'최근접_유사도':'first','절대오차_log10':'mean'})
    corr.append([method,m,len(g),len(cg),g['최근접_유사도'].min(),g['최근접_유사도'].median(),g['최근접_유사도'].max(),spearmanr(g['최근접_유사도'],g['절대오차_log10']).statistic,spearmanr(cg['최근접_유사도'],cg['절대오차_log10']).statistic])
    for bin_,h in g.groupby('유사도구간',observed=False):
        summary.append([method,m,str(bin_),len(h),h['조성키'].nunique(),h['절대오차_log10'].mean(),h['절대오차_log10'].median(),(h['절대오차_log10']<=1).mean(),h.groupby('조성키')['절대오차_log10'].mean().mean()])
s=pd.DataFrame(summary,columns=['검증방식','모델코드','유사도구간','기록수','조성수','MAE','MedAE','10배이내비율','조성동일가중MAE']);c=pd.DataFrame(corr,columns=['검증방식','모델코드','기록수','조성수','최소유사도','중앙유사도','최대유사도','Spearman_record','Spearman_composition'])
r.to_csv(P/'AD_record_results.csv',index=False,encoding='utf-8-sig');s.to_csv(P/'AD_bin_summary.csv',index=False,encoding='utf-8-sig');c.to_csv(P/'AD_correlation.csv',index=False,encoding='utf-8-sig')
print(c.to_string(index=False));print(s.to_string(index=False));
# full-width 2-panel figure, numerical data only
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,ax=plt.subplots(1,2,figsize=(7.1,3.05),layout='constrained'); strict=r[r['검증방식']==methods[1]]; aa=strict[strict['모델코드']=='A']; ax[0].scatter(aa['최근접_유사도']*100,aa['절대오차_log10'],s=9,alpha=.43,c='#416b91',edgecolors='none');ax[0].set(xlabel='Nearest training composition overlap (%)',ylabel='Absolute error (log$_{10}$)',title='(a) Model A: strict split');ax[0].text(.03,.96,f'n = 449; Spearman ρ = {c[(c.검증방식==methods[1])&(c.모델코드=="A")].Spearman_record.iloc[0]:.3f}',transform=ax[0].transAxes,va='top',fontsize=9);ax[0].grid(alpha=.15)
ss=s[s['검증방식']==methods[1]]; pos=np.arange(4); colors=['#416b91','#bd8651','#5c9288']
for i,m in enumerate(['A','B','C']):
    t=ss[ss['모델코드']==m];ax[1].bar(pos+(i-1)*.24,t.MAE,width=.23,label=m,color=colors[i]);
a=ss[ss['모델코드']=='A'];ax[1].set_xticks(pos,[f'{lab}\n(n={n})' for lab,n in zip(labels,a.기록수)],fontsize=8);ax[1].set(xlabel='Overlap interval',ylabel='MAE (log$_{10}$)',title='(b) Strict split by overlap');ax[1].legend(frameon=False,ncol=3,loc='upper right');ax[1].grid(axis='y',alpha=.15); ax[1].set_ylim(0,max(ss.MAE.max()*1.22,2))
fig.savefig(P/'AD_figure.png',dpi=400,bbox_inches='tight',facecolor='white');plt.close(fig)
(P/'metadata.json').write_text(json.dumps({'source_zip_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_csv_sha256':hashlib.sha256(raw).hexdigest(),'numpy':np.__version__,'pandas':pd.__version__,'method':'1 - 0.5 L1 distance of renormalized saved composition keys; training-only nearest unique composition; no retraining; ties lowest original row','bins':[0,.8,.9,.95,1],'note':'Exploratory descriptive analysis; no independent validation or calibrated prediction interval'},ensure_ascii=False,indent=2))
