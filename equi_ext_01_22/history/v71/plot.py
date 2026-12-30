import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
p=Path(__file__).parent
g=pd.read_csv(p/'output/gaps.csv')
fig,ax=plt.subplots(figsize=(7.1,2.42))
for m,c,name,pos in [(1,'#32659B','Sparse',1.8),(4,'#047867','Dense',22)]:
 a=g.query('m==@m')
 ax.plot(a.budget_d,100*a.recall,color=c,lw=2.1,marker='o' if m==4 else 's',markersize=5)
 ax.text(8.23,pos,name,color=c,weight='bold',va='center')
 for x,y in zip(a.budget_d,100*a.recall):
  ax.text(x,y+1.6,f'{y:.1f}',ha='center',color=c,fontsize=9,weight='bold')
ax.set_xticks([1,2,4,5,8],['d','2d','4d','5d','8d'])
ax.set(ylim=(-.4,31),xlim=(.6,9.55),yticks=[0,10,20,30])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=5,labelcolor='#456077',labelsize=9)
ax.set_axisbelow(True);ax.grid(axis='y',color='#d4dee5')
ax.set_title('Screening recall gain over CTS (percentage points)',loc='left',fontsize=11,fontweight='bold',color='#122e45')
fig.tight_layout(pad=.45)
fig.savefig(p/'budget.png',dpi=230)
