"""Post-hoc denominator and cancellation audit. No fitting and no tuning."""
from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun/pilot')
cell=['d','n','m'];unit=cell+['rep']
N=pd.read_csv(out/'nodes.csv');G=pd.read_csv(out/'graphs.csv')
D=N.assign(any_out=N.outside>0,any_front=N.true_frontier>0)
rows=[]
for outcome in ['any_out','any_front']:
 for key,z in D.groupby(unit):
  y=z[outcome].to_numpy()
  if not y.any() or y.all():continue
  r={**dict(zip(unit,key)), 'outcome':outcome}
  for label in ('hgb','control','full'):
   v=z[label+'_score'].to_numpy();gap=v[y,None]-v[None,~y]
   r[label]=np.mean((gap>0)+.5*(gap==0))
  rows.append(r)
A=pd.DataFrame(rows);A.to_csv(out/'posthoc_auc.csv',index=False)
print(A.groupby('outcome').size())
print(A.groupby(['outcome']+cell)[['hgb','control','full']].mean().groupby('outcome').mean())
T=G.assign(initial_tp=G.tp-G.reserve_tp)
print(T.groupby('method')[['reserve_hits','reserve_tp','initial_tp','tp','fp' if 'fp' in T else 'pred']].sum())
print(pd.crosstab(D.kind,D.any_out))
print('raw alarm',pd.crosstab(D.mask_flag,D.any_front))
print('raw thresholds',[(d,n,next(c for c in range(n+1) if sum(__import__('math').comb(n,i)*.25**i*.75**(n-i) for i in range(c,n+1))<=.05/d)) for d in [32,64] for n in [64,192]])
