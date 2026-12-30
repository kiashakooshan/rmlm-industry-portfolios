"""Compute feature and block contrasts directly from the supplied 9504 graph records."""
import sys,itertools as it
from pathlib import Path
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError("assertions required")
src=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
x=pd.read_csv(src/'metrics.csv.gz')
assert len(x)==88*108 and not x.duplicated(['id','arm']).any()
metrics=['recall','equal','AP','aucDC','aucDI','negC','negI','r1','r2','r4','r8']
def name(n):return f's{n:03}'
labels=['rank_0.1','log_0.1','log_0.5','forward','reverse','difference','log_n','log_d','log_k']
groups=['partial','gain','counts']
block=[7,56,448];arms=sorted(x.arm.unique());p={a:j for j,a in enumerate(arms)}
W=np.zeros((9,len(arms)));num=0
for order in it.permutations(range(3)):
 for slots in it.product(list(it.permutations(range(3))),repeat=3):
  v=0;num+=1
  for g in order:
   for i in slots[g]:
    j=g*3+i;W[j,p[name(v)]]-=1;v+=1<<j;W[j,p[name(v)]]+=1
  assert v==511
assert num==1296
W/=num
assert (np.abs(W).sum(0)>0).sum()==80
def delta(a,b):return np.eye(len(arms))[p[a]]-np.eye(len(arms))[p[b]]
def contrast(i,j):return delta(name(i),name(j))
total=contrast(511,0)
np.testing.assert_allclose(W.sum(0),total,atol=1e-12)
rows=[];effects=[]
for (partition,m),t in x.groupby(['partition','m']):
 ids=t[['scenario','d','id']].drop_duplicates().sort_values(['scenario','d','id'])
 assert len(ids)==27 and ids.groupby(['scenario','d']).size().eq(3).all()
 T=np.stack([t[t.arm==a].set_index('id').loc[ids.id,metrics].to_numpy() for a in arms])
 idx=np.random.default_rng(72000+m).integers(0,3,size=(10000,9,3))+np.arange(9)[None,:,None]*3
 hist=np.stack([np.bincount(q.flatten(),minlength=27) for q in idx])/27
 def calc(level,term,mode,weight):
  g=np.tensordot(weight,T,axes=1)
  mean=g.mean(axis=0)
  lo,hi=np.quantile(hist@g,[.025,.975],axis=0)
  for j,k in enumerate(metrics):
   rows.append([partition,m,level,term,mode,k,mean[j],lo[j],hi[j],sum(g[:,j]>1e-12),sum(abs(g[:,j])<=1e-12),sum(g[:,j]< -1e-12)])
  for r,v in zip(ids.itertuples(),g):effects.append([partition,m,r.scenario,r.d,r.id,level,term,mode,*v])
 for j,l in enumerate(labels+groups):
  a=1<<j if j<9 else block[j-9]
  wt=W[j] if j<9 else W[3*(j-9):3*(j-8)].sum(0)
  level='feature' if j<9 else 'group'
  if level=='group':
   rem=[k for k in block if k!=a]
   check=sum(contrast(v+a,v)*(1/3 if v in [0,511-a] else 1/6) for v in [0,*rem,511-a])
   np.testing.assert_allclose(check,wt,atol=1e-12)
  calc(level,l,'allocated',wt)
  calc(level,l,'first',contrast(a,0))
  calc(level,l,'last',contrast(511,511-a))
 calc('total','nine','net',total)
 for a in ['noP','noG','noDerived','noC','noGderived','noNine','noNineDerived']:
  calc('44',a,'full_minus_reduced',delta('full44',a))
 for u,v in it.combinations(range(3),2):
  a,b=block[u],block[v]
  calc('interaction',groups[u]+'_'+groups[v],'on17',contrast(a+b,a)-contrast(b,0))
summary=pd.DataFrame(rows,columns='partition m level term mode metric estimate lo hi plus ties minus'.split())
summary.to_csv(dest/'effects.csv',index=False)
pd.DataFrame(effects,columns='partition m scenario d id level term mode'.split()+metrics).to_csv(dest/'effects_per_graph.csv.gz',index=False,compression={'method':'gzip','mtime':0})
for role in ['development','validation']:
 q=summary.query("partition==@role and m==4 and metric=='recall'")
 print(role);print((100*q.pivot(index=['level','term'],columns='mode',values='estimate')).round(3).to_string())
print('PASS exact allocation, 1296 orders, 80 subsets, independent group check')
