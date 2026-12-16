from pathlib import Path
import argparse
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();D=a.out
r=pd.read_csv(D/'SHAP_record_values.csv');imp=pd.read_csv(D/'SHAP_feature_importance.csv');f=pd.read_csv(D/'SHAP_fold_importance.csv');els=imp.element.head(8).tolist(); y=np.arange(len(els));rng=np.random.default_rng(42)
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':9,'font.family':'DejaVu Sans'})
fig,axs=plt.subplots(2,1,figsize=(5.1,5.65),gridspec_kw={'height_ratios':[1,1.15]});ax=axs[0];ax.barh(y,imp.mean_abs_SHAP.head(8),height=.60,color='#426d91',label='Pooled OOF mean');
for j,e in enumerate(els):ax.scatter(f[e],np.full(len(f),j),s=13,facecolor='white',edgecolor='#263c4b',linewidth=.6,zorder=3)
ax.set_yticks(y,els);ax.invert_yaxis();ax.set_xlabel('Mean absolute SHAP (log$_{10}$)');ax.set_xlim(0,1.67);ax.set_title('(a) Global importance and fold variation',loc='left',fontweight='bold',fontsize=10);ax.scatter([],[],s=13,facecolor='white',edgecolor='#263c4b',label='Individual fold mean');ax.legend(loc='lower right',fontsize=8,frameon=False);ax.spines[['top','right']].set_visible(False)
ax=axs[1];norm=Normalize(0,1)
for j,e in enumerate(els):
 # vertical jitter is a display-only offset and does not change SHAP coordinates
 vals=r['SHAP_'+e]; frac=r['fraction_'+e]; order=rng.permutation(len(r)); jitter=rng.uniform(-.27,.27,len(r)); sc=ax.scatter(vals.iloc[order],j+jitter,c=frac.iloc[order],cmap='viridis',norm=norm,s=7,alpha=.62,linewidth=0,rasterized=True)
ax.axvline(0,color='#666',linewidth=.8);ax.set_yticks(y,els);ax.invert_yaxis();ax.set_xlabel('Signed SHAP (log$_{10}$)');ax.set_title('(b) Held-out record contributions',loc='left',fontweight='bold',fontsize=10);ax.spines[['top','right']].set_visible(False);cb=fig.colorbar(sc,ax=ax,orientation='horizontal',pad=.22,aspect=35,shrink=.8);cb.set_label('Element atomic fraction');cb.set_ticks([0,.25,.5,.75,1]);fig.subplots_adjust(left=.13,right=.97,top=.94,bottom=.10,hspace=.53);fig.savefig(D/'SHAP_figure.png',dpi=400,bbox_inches='tight',pad_inches=.06);plt.close(fig)
