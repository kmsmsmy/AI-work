import argparse
from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args();d=a.dir
f=pd.read_csv(d/'full_oof.csv');b=pd.read_csv(d/'sd_quartiles.csv');s=pd.read_csv(d/'interval_summary.csv')
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'legend.fontsize':7.5,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(2,1,figsize=(4.3,4.9),layout='constrained',gridspec_kw={'height_ratios':[1,1]})
ax[0].scatter(f.sd,f.error,s=9,alpha=.43,color='#416B91',edgecolors='none');ax[0].set(xlabel='Tree prediction SD (log scale)',ylabel='Absolute error (log scale)');ax[0].text(.03,.96,'(a)  ρ = 0.476; n = 449',transform=ax[0].transAxes,va='top',fontweight='bold');ax[0].grid(alpha=.16)
xs=np.arange(4);ax[1].bar(xs,b.MAE,color='#477CA7',width=.68);ax[1].set_xticks(xs,[f'{q}\n(n={n})' for q,n in zip(b.sd_quartile,b.n)]);ax[1].set(xlabel='Tree-SD quartile',ylabel='OOF MAE (log scale)',ylim=(0,2.35));ax[1].text(.03,.96,'(b)',transform=ax[1].transAxes,va='top',fontweight='bold');ax[1].bar_label(ax[1].containers[0],fmt='%.3f',padding=3,fontsize=8);ax[1].grid(axis='y',alpha=.18)
fig.savefig(d/'uncertainty_figure.png',dpi=350,facecolor='white');plt.close(fig)
