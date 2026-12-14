import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).parent
x=pd.read_csv(root/'per_graph.csv');w=x.pivot(index=['cohort','scenario','rep','mechanism'],columns='method',values='ap');r=np.random.default_rng(67195);res=[]
for cohort,a in w.groupby(level=0):
    for m,b in [('old_full','old_pair'),('old_path','old_pair'),('old_full','old_path'),('old_path','old_node'),('mixed_full','old_full'),('mixed_full','mixed_pair')]:
        z=(a[m]-a[b]).dropna().to_numpy()
        if len(z):
            lo,hi=np.quantile(z[r.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975]);res.append(dict(cohort=cohort,method=m,baseline=b,n=len(z),delta=z.mean(),lo=lo,hi=hi))
pd.DataFrame(res).to_csv(root/'paired_ablation.csv',index=False)
