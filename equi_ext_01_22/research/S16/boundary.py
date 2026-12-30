"""Post-hoc algebraic negative control on the same fixed candidates. No change to decoder, eligibility, or fitted models."""
from methods import *
count=bad=0;worst=0.
for q in cache(1):
 meta=q['meta']
 X,_=sim(meta['d'],meta['n'],meta['m'],np.random.default_rng(np.random.SeedSequence(list(map(int,meta['id'].split('_'))))))
 assert sha(X.tobytes())==meta['xhash']
 z,b,P=prep(X)
 for i,j in q['edges']:
  ps=np.flatnonzero(q['A'][:,j]);y=z[:,j]
  f=np.maximum(b[j],P[j,ps].max(0)) if len(ps) else b[j]
  p0=z[:,i]+np.min(y-z[:,i])
  h=np.maximum(0,np.abs(y-np.maximum(f,p0))-np.abs(y-f))
  count+=1;bad+=int((h>1e-12).any());worst=max(worst,h.max())
assert count==9011 and bad==0
print('fixed eligible pairs',count,'pairs with any harm > 1e-12 at q=0',bad,'max row harm',worst)
