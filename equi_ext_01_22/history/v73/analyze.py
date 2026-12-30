"""Summaries from paired graphs. Input scores are fractions. Intervals are descriptive."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError('assertions required')
src,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=True)
x=pd.read_csv(src/'per_graph.csv.gz');x0=x.query('salt==0')
assert len(x0)==756 and x.failure.sum()==0 and x.budget.eq(5*x.d).all()
metrics=['screen','f1','precision','recall','shd','gen_f1','cap','ceiling','edges','target','hits','tp','reversed','tie_cut','tie_stop','failure']
arms=['HGB','LR','Partial','Spearman','CTS','SignedP','SignedR']
subsets=[('all','all')]+[(k,str(z)) for k in ['m','scenario','d'] for z in sorted(x[k].unique())]
res=[];pairs=[]
for part,t in x0.groupby('partition'):
 for k,z in subsets:
  g=t if k=='all' else t[t[k].astype(str)==z]
  ix=g[['id','scenario','d','m']].drop_duplicates().sort_values(['scenario','d','m','id'])
  assert ix.groupby(['scenario','d','m']).size().eq(3).all()
  n=len(ix)
  rng=np.random.default_rng(730017)
  W=rng.multinomial(3,[1/3]*3,size=(10000,n//3)).reshape(10000,n)/n
  T={a:g[g.arm==a].set_index('id').loc[ix.id,metrics].to_numpy() for a in arms}
  for a in arms:res.append([part,k,z,n,a,*T[a].mean(0)])
  for A,B in [('HGB',a) for a in arms[1:]]+[('LR',a) for a in arms[2:]]:
   D=T[A]-T[B];lo,hi=np.quantile(W@D,[.025,.975],axis=0)
   for j,name in enumerate(metrics):
    v=D[:,j]
    pairs.append([part,k,z,n,A,B,name,v.mean(),lo[j],hi[j],(v>1e-12).sum(),(abs(v)<=1e-12).sum(),(v< -1e-12).sum()])
means=pd.DataFrame(res,columns=['partition','by','value','graphs','arm',*metrics])
means.to_csv(out/'means.csv',index=False)
p=pd.DataFrame(pairs,columns='partition by value graphs left right metric diff low high positive zero negative'.split())
p.to_csv(out/'contrasts.csv',index=False)
print(p.query("metric=='f1' & (by=='all' | (by=='m' & right=='LR'))").round(6).to_string(index=False))
x.groupby(['partition','arm','salt'])[metrics].mean().to_csv(out/'salts.csv')
x0.groupby(['partition','m','d','scenario','arm'])[metrics].mean().to_csv(out/'cells.csv')
q=np.load(src/'predictions.npz',allow_pickle=False)
rows=[]
for r in x0[x0.arm=='HGB'].itertuples():
 def bits(a,k):return np.unpackbits(q[f'{r.id}__{a}_0_{k}']).astype(bool)
 for a in arms[1:]:
  h,y=bits('HGB','m'),bits('HGB','a');b,z=bits(a,'m'),bits(a,'a')
  rows.append([r.partition,r.id,r.m,r.scenario,r.d,a,(h&b).sum()/h.sum(),(h^b).sum()//2,int(np.array_equal(y,z)),(y^z).sum(),(y&z).sum()/max(1,(y|z).sum())])
ov=pd.DataFrame(rows,columns='partition id m scenario d comparator shared_fraction replacements identical_DAG directed_difference Jaccard'.split())
ov.to_csv(out/'overlap.csv',index=False)
print(ov.query("comparator=='LR'").groupby(['partition','m'])[['shared_fraction','replacements','identical_DAG','directed_difference']].mean())
