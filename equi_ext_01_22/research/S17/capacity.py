"""Diagnostic feasible oracle, never used as a model. Walk true candidates by hash, not score."""
from generate import *
import pandas as pd
def feasible(q,limit):
 A=q['A'].copy();count=np.zeros(len(A),int);T=q['T']
 for h in sorted(range(len(q['edges'])),key=q['codes'].__getitem__):
  i,j=q['edges'][h]
  if T[i,j] and count[j]<limit and A[:,j].sum()<10 and not reach(A)[j,i]:
   A[i,j]=True;count[j]+=1
 assert nx.is_directed_acyclic_graph(nx.from_numpy_array(A,create_using=nx.DiGraph))
 assert (A<=q['mask']).all()
 return metrics(T,A)['f1'],count.sum()
rr=[]
for q in cache(1):
 T=q['T'];A=q['A'];P=np.zeros_like(A)
 for i,j in q['edges']:P[i,j]=T[i,j]
 r={'id':q['meta']['id']}
 for k in (1,2,10):
  f,hits=feasible(q,k)
  b=np.minimum(P.sum(0),np.minimum(k,10-A.sum(0))).sum()
  assert hits<=b
  r['lower_'+str(k)]=f;r['upper_'+str(k)]=2*((A&T).sum()+b)/(T.sum()+A.sum()+b)
  r['hits_'+str(k)]=hits;r['cap_'+str(k)]=b
 rr.append(r)
df=pd.DataFrame(rr).merge(pd.read_csv(out/'bounds.csv')[['id','n','m','ub_one','allpen']],on='id',validate='one_to_one')
np.testing.assert_allclose(df.ub_one,df.upper_1)
df.to_csv(out/'capacity.csv',index=False)
print(df.mean(numeric_only=True))
print(df.groupby(['n','m'])[['lower_1','lower_2','lower_10','upper_10','allpen']].mean())
for k in (1,2,10):
 print(k,'exact bounds',sum(df['hits_'+str(k)]==df['cap_'+str(k)]),'exceeded by allpen',sum(df.allpen>df['upper_'+str(k)]+1e-12))
