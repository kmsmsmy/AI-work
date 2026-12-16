from pathlib import Path
import argparse
import pandas as pd,numpy as np,matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=pd.read_csv(a.out/'learning_summary.csv');x=s.fraction*100
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(4.5,3.25),layout='constrained')
for y,sd,label,color,marker in [('val_MAE','val_SD','Validation','#315f86','o'),('train_MAE','train_SD','Training','#a76a3b','s'),('baseline_MAE','baseline_SD','Median baseline','#707070','^')]:
 ax.errorbar(x,s[y],yerr=s[sd],label=label,color=color,marker=marker,markersize=4,capsize=3,linewidth=1.4,linestyle='--' if y=='baseline_MAE' else '-')
ax.set(xlabel='Training groups retained (%)',ylabel='MAE (log scale target)',xticks=x,ylim=(0,2.2));ax.grid(axis='y',alpha=.18);ax.legend(loc='center right',frameon=False);ax2=ax.secondary_xaxis('top');ax2.set_xticks(x);ax2.set_xticklabels([f'{v:.0f}' for v in s.mean_train_n]);ax2.set_xlabel('Mean training records',fontsize=8);ax2.tick_params(labelsize=8)
fig.savefig(a.out/'learning_figure.png',dpi=450,bbox_inches='tight',pad_inches=.05);plt.close(fig)
