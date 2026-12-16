from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;r=pd.read_csv(p/'external_predictions.csv');b=pd.read_csv(p/'similarity_bins.csv');c=pd.read_csv(p/'interval_summary.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':7,'figure.dpi':300})
fig,ax=plt.subplots(3,1,figsize=(4.5,8.2),gridspec_kw={'height_ratios':[1.4,1,1]});colors=['#386890','#B76D35'];cohorts=['na_temperature_primary','numeric_temperature_sensitivity'];labels=['Temperature not recorded (n=155)','Numeric temperature (n=54)']
for name,color,label in zip(cohorts,colors,labels):
 d=r[r.eval_status==name];ax[0].scatter(d.actual,d.pred,s=14,alpha=.75,color=color,edgecolors='none',label=label)
ax[0].plot([-32,0],[-32,0],color='0.5',ls='--',lw=.9);ax[0].set(xlim=(-32,0),ylim=(-32,0),xlabel='Reference log$_{10}$(S/cm)',ylabel='Predicted log$_{10}$(S/cm)',title='(a) Retrospective external prediction');ax[0].legend(loc='upper left',frameon=False);ax[0].grid(alpha=.15)
for i,(name,color,label) in enumerate(zip(cohorts,colors,labels)):
 d=b[b.cohort==name].set_index('bin').loc[['below80','80to90','90to95','95plus']];xx=np.arange(4)+(i-.5)*.36;bars=ax[1].bar(xx,d.MAE,width=.34,color=color,label=label);ax[1].bar_label(bars,labels=[str(n) for n in d.n],padding=2,fontsize=7)
ax[1].set(xticks=np.arange(4),xticklabels=['<80','80–90','90–95','≥95'],ylabel='MAE (log$_{10}$)',xlabel='Nearest composition overlap (%)',title='(b) Error by overlap (labels: record counts)',ylim=(0,12));ax[1].grid(axis='y',alpha=.15)
for i,(name,color,label) in enumerate(zip(cohorts,colors,labels)):
 d=c[(c.cohort==name)&(c.target==.9)].set_index('method').loc[['constant','scaled']];xx=np.arange(2)+(i-.5)*.34;bars=ax[2].bar(xx,d.group_coverage*100,width=.32,color=color);ax[2].bar_label(bars,fmt='%.1f',padding=2,fontsize=7)
ax[2].axhline(90,color='0.4',ls='--',lw=.9);ax[2].set(xticks=np.arange(2),xticklabels=['Constant width','SD-scaled'],ylim=(0,112),ylabel='Group coverage (%)',title='(c) External coverage, 90% target');ax[2].grid(axis='y',alpha=.15)
fig.tight_layout(pad=1.3);fig.savefig(p/'external_figure.png',dpi=350,bbox_inches='tight');plt.close(fig)
