# Exploratory baseline after seeing results: uniform allocation among all nonedges
from pathlib import Path
import sys
import pandas as pd,numpy as np
out=Path(sys.argv[1]);x=pd.read_csv(out/'nonedge.csv')
rows=[]
for (m,k,name),t in x.groupby(['m','take','method']):
 q=t.sort_values(['scenario','d','id'])
 a=(q.common-q.pool_common).values
 ix=(3*np.arange(9)[None,:,None]+np.random.default_rng(71261+m).integers(0,3,(10000,9,3))).reshape(10000,27)
 low,high=np.quantile(a[ix].mean(1),[.025,.975])
 rows.append(dict(m=m,take=k,method=name,expected=q.pool_common.mean(),actual=q.common.mean(),delta=a.mean(),lo=low,hi=high,below=(a< -1e-12).sum(),tied=(abs(a)<=1e-12).sum(),above=(a>1e-12).sum()))
p=pd.DataFrame(rows);p.to_csv(out/'pool.csv',index=False);print(p.query('m==4 and take==1').to_string(index=False))
