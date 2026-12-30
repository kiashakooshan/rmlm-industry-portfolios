"""Exploratory oracle diagnostic, after outcomes. No model selection, scores on fit data only.
Within each destination, condition on each possible first edge, then compare remaining truth against errors.
"""
from generate import *
import pandas as pd
def cmp(delta):
 return np.mean((delta>1e-12)+.5*(np.abs(delta)<=1e-12))
rows=[];cases=0;worst=0.
for q in cache(1):
 m=q['meta'];X,_,T=simulate(list(map(int,m['id'].split('_'))));z,b,P=prep(X)
 assert np.array_equal(T,q['T'])
 groups=defaultdict(list)
 for i,j in q['edges']:groups[j].append(i)
 for j,V in groups.items():
  ps=np.flatnonzero(q['A'][:,j]);y=z[:,j]
  f=np.maximum(b[j],P[j,ps].max(0)) if len(ps) else b[j]
  D=lambda x:np.abs(y-f)-np.abs(y-np.maximum(f,x))
  h=P[j,V];di=D(h);before=di.sum(1)
  for a in range(len(V)):
   if len(V)<2:continue
   keep=np.arange(len(V))!=a;truth=T[V,j][keep]
   overlap=D(np.minimum(h,h[a]))
   joint=D(np.maximum(h,h[a]))
   error=np.max(np.abs(joint-(di+di[a]-overlap)))
   worst=max(worst,error);assert error<1e-12
   cases+=keep.sum()
   after=(joint-di[a]).sum(1)[keep];start=before[keep]
   r=dict(correct=int(T[V[a],j]),leading=int(a==np.argmax(before)),id=m['id'],j=j,first=V[a],n=m['n'],d=m['d'],m=m['m'],remaining=len(after),true=truth.sum(),no_gain_true=sum(after[truth]<=1e-12),no_gain_false=sum(after[~truth]<=1e-12))
   if truth.any() and (~truth).any():
    for label,v in [('before',start),('after',after)]:
     r[label]=cmp(v[truth,None]-v[None,~truth])
   rows.append(r)
df=pd.DataFrame(rows);df.to_csv(out/'interaction.csv',index=False)
print('ordered pairs checked',cases,'max identity error',worst)
for name,dd in [('true',df[df.correct==1]),('false',df[df.correct==0]),('largest fit reduction',df[df.leading==1])]:
 print(name)
 print(dd[['remaining','true','no_gain_true','no_gain_false']].sum())
 u=dd.dropna().groupby(['d','n','m','id','j'])[['before','after']].mean()
 v=u.groupby(level=[0,1,2,3]).mean()
 print('mixed first choices, destinations, graphs',len(dd.dropna()),len(u),len(v))
 print(v.groupby(level=[0,1,2]).mean())
 print('mean over available graphs',v.mean())
