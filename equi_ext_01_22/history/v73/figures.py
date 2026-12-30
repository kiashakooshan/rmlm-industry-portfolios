from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.labelcolor':'#264159','text.color':'#193651','xtick.color':'#344F65','ytick.color':'#213D55','font.size':9.6,'xtick.major.size':0,'ytick.major.size':0})
ink='#123552';teal='#00786F';plum='#67549A';gold='#A75319'
c=pd.read_csv(p/'data/contrasts.csv').query('by=="all" & metric=="f1" & left=="HGB"')
fig,ax=plt.subplots(figsize=(7.25,2.58))
order=['LR','SignedP','Partial','CTS','SignedR','Spearman']
for j,(part,label,col,shift) in enumerate([('development','Development',teal,.13),('validation','Validation',plum,-.13)]):
 a=c.query('partition==@part').set_index('right').loc[order]
 v,l,h=a[['diff','low','high']].values.T*100;y=np.arange(5,-1,-1)+shift
 ax.errorbar(v,y,xerr=[v-l,h-v],label=label,fmt='o' if j==0 else 's',ms=4.6,lw=1.55,color=col,capsize=2.3)
 for b,t,u in zip(v,y,h):
  if j==0:ax.text(u+.16,t+.03,f'{b:+.2f}',fontsize=9,va='center',fontweight='bold',color=col)
ax.axvline(0,lw=1,color='#91A6B3');ax.grid(axis='x',color='#DCE5EB',lw=.75);ax.set_axisbelow(True)
ax.set_yticks(range(5,-1,-1),['Logistic regression','Signed partial','Pooled partial','Tail statistic','Signed Spearman','Absolute Spearman'])
ax.set_xlim(-.36,14.75);ax.set_xticks(range(0,15,2));ax.set_ylim(-.48,5.5)
ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=9,handlelength=1.3,columnspacing=1.1)
ax.set_title('Directed F1 difference in percentage points  /  HGB minus comparator',loc='left',fontsize=10.4,fontweight='bold',pad=6)
fig.tight_layout(pad=.28);fig.savefig(p/'gaps.png',dpi=300)
o=pd.read_csv(p/'data/overlap.csv').query('comparator=="LR"')
fig,axs=plt.subplots(1,2,figsize=(7.25,2.65),sharey=True)
for ax,m,label in zip(axs,[1,4],['Sparse graphs','Dense graphs']):
 g=o.query('m==@m')
 for part,cx,mk in [('development',teal,'o'),('validation',plum,'s')]:
  a=g[g.partition==part]
  ax.scatter(100*(1-a.shared_fraction),a.directed_difference,marker=mk,s=20,alpha=.73,edgecolor='white',linewidth=.38,color=cx,label=part.title())
 ax.set_title(label,loc='left',fontsize=11,fontweight='bold')
 ax.set_xticks([0,10,20,30,40]);ax.set_xlim(-1,42)
 ax.xaxis.set_major_formatter(PercentFormatter(100));ax.set_ylim(-2.5,max(14,o.directed_difference.max()+3))
 ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE6EB');ax.axhline(0,lw=.7,color='#90A4B2',zorder=0)
 ax.text(.03,.92,f"Identical DAGs on {g.identical_DAG.sum()} of 54",transform=ax.transAxes,va='top',fontsize=9,color=ink,backgroundcolor='white')
axs[0].legend(loc='center left',fontsize=8.7,frameon=False);axs[0].set_ylabel('Directed edges in only one output',fontsize=9)
fig.supxlabel('Fraction of HGB candidate pairs absent from the logistic mask',fontsize=9.4,y=.03)
fig.tight_layout(pad=.45,rect=[0,.07,1,1]);fig.savefig(p/'agreement.png',dpi=300)
print(o.groupby('m')[['shared_fraction','directed_difference','identical_DAG']].agg(['min','max','sum']))
