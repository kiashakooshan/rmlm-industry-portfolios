"""Post-hoc oracle. For a common destination, remove one true and one false candidate.
Re-score exactly the SAME remaining pairs after including only one of these two in the envelope.
Local ordering diagnostic. No logical cycle constraints or parent limit on the next step here.
"""
from generate import *
import pandas as pd
def cmp(x):
 a=x[:,None]-x[None,:]
 return (a>1e-12)+.5*(np.abs(a)<=1e-12)
rows=[]
for q in cache(1):
 m=q['meta'];X,_,T=simulate(list(map(int,m['id'].split('_'))));z,b,P=prep(X)
 groups=defaultdict(list)
 for i,j in q['edges']:groups[j].append(i)
 for j,V in groups.items():
  t=np.where(T[V,j])[0];w=np.where(~T[V,j])[0]
  if min(len(t),len(w))<2:continue
  ps=np.flatnonzero(q['A'][:,j]);y=z[:,j]
  f=np.maximum(b[j],P[j,ps].max(0)) if len(ps) else b[j]
  h=P[j,V]
  def ranks(f):return cmp((-np.abs(y-np.maximum(f,h))).sum(1))
  base=ranks(f);new=[ranks(np.maximum(f,v)) for v in h]
  for a,l in itertools.product(t,w):
   ix=np.ix_(t[t!=a],w[w!=l])
   rows.append(dict(id=m['id'],j=j,good_first=V[a],bad_first=V[l],before=base[ix].mean(),good=new[a][ix].mean(),bad=new[l][ix].mean()))
df=pd.DataFrame(rows);df.to_csv(out/'paired_first.csv',index=False)
u=df.groupby(['id','j'])[['before','good','bad']].mean()
v=u.groupby(level=0).mean()
print('contrasts, destinations, graphs',len(df),len(u),len(v))
print(v.mean())
for x,y in [('good','before'),('bad','before'),('good','bad')]:
 a=(v[x]-v[y]).to_numpy()*100
 print(x,y,'mean pp',a.mean(),'simple descriptive graph bootstrap',np.percentile(np.random.default_rng(2712).choice(a,(5000,len(a))).mean(1),[2.5,97.5]))
