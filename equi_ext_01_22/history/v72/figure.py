from pathlib import Path
import pandas as pd
import numpy as np,matplotlib.pyplot as plt
p=Path(__file__).parent
t=pd.read_csv(p/'data/effects.csv').query('level=="group" & mode=="allocated" & metric=="recall" & m==4')
fig,ax=plt.subplots(figsize=(7.2,2.25))
for key,desc,c,y in [('development','Development','#006D65',.13),('validation','Validation','#395B96',-.13)]:
 a=t[t.partition==key].set_index('term').loc[['partial','gain','counts']]
 val,low,hi=a[['estimate','lo','hi']].values.T*100
 pos=np.arange(2,-1,-1)+y
 ax.errorbar(val,pos,xerr=np.array([val-low,hi-val]),fmt='o' if y>0 else 's',color=c,ms=5,capsize=3,lw=1.7,label=desc)
 for i,v,b in zip(pos,val,hi):ax.text(b+.14,i,f'{v:.2f}',color=c,va='center',fontsize=9,fontweight='bold')
ax.set_xlim(0,9.8);ax.set_ylim(-.47,2.54)
ax.set_yticks([2,1,0],['Partial correlations','Max-Plus gains','Count descriptors'])
ax.set_xticks([0,2,4,6,8]);ax.grid(axis='x',alpha=.3)
ax.tick_params(length=0,pad=5,labelsize=9,labelcolor='#203551');ax.spines[:].set_visible(False)
ax.legend(loc='lower right',frameon=False,fontsize=9)
ax.set_title('Allocated gain in screening recall (percentage points)',loc='left',color='#18364D',weight='bold',fontsize=10.5,pad=6)
fig.tight_layout(pad=.4);fig.savefig(p/'groups.png',dpi=250)
