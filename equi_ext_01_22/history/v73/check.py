"""Independent full-sort verification, optional X-only reconstruction of all tie priorities."""
from pathlib import Path
import sys,hashlib,io,zipfile
import pandas as pd,numpy as np
if not __debug__:raise RuntimeError('assertions required')
p=Path(sys.argv[1]);X=zipfile.ZipFile(sys.argv[2]) if len(sys.argv)>2 else None
s=np.load(p/'scores.npz',allow_pickle=False);z=np.load(p/'predictions.npz',allow_pickle=False)
x=pd.read_csv(p/'per_graph.csv.gz');r=pd.read_csv(p/'receipts.csv.gz',keep_default_na=False)
assert len(x)==len(r)==3780 and x.id.nunique()==108 and x.failure.sum()==0
panel=pd.read_csv(p/'panel.csv').set_index('id')
assert panel.X_sha256.nunique()==108
cnt=split=0;dig=lambda b:hashlib.sha256(b).digest()
for id,group in r.groupby('id'):
 d=int(panel.loc[id,'d']);b=5*d;ij=np.triu_indices(d,1)
 if X:
  part=panel.loc[id,'partition'];assert part in ['development','validation']
  raw=X.read(part+'/'+id+'/X.csv');assert dig(raw).hex()==panel.loc[id,'X_sha256']
  arr=np.loadtxt(io.BytesIO(raw),delimiter=',')
  keys=[dig(c.astype('<f8').tobytes()) for c in arr.T]
 for arm,t in group.groupby('arm'):
  v=s[id+'__'+arm]
  c=sorted(v,reverse=True)[b-1]
  top=set(np.flatnonzero(v>c+1e-12));band=set(np.flatnonzero((v>=c-1e-12)&(v<=c+1e-12)))
  for row in t.itertuples():
   k=id+'__'+arm+'_'+str(row.salt)
   mask=np.unpackbits(z[k+'_m'])[:len(v)].astype(bool)
   selected=set(np.flatnonzero(mask))
   assert len(selected)==b and top<=selected<=top|band
   if X:
    def h(t):
     i,j=ij[0][t],ij[1][t]
     return dig(b'EQUI73'+bytes([row.salt])+min(keys[i],keys[j])+max(keys[i],keys[j]))
    assert top|set(sorted(band,key=h)[:b-len(top)])==selected
   a=np.unpackbits(z[k+'_a'])[:d*d].reshape(d,d).astype(bool)
   u=np.zeros((d,d),bool);u[ij]=mask;u|=u.T.copy()
   assert dig(a.tobytes()).hex()==row.prediction_sha256 and dig(u.tobytes()).hex()==row.mask_sha256
   assert (a<=u).all() and not a.diagonal().any() and a.sum(0).max()<=10
   assert np.all((a|a.T)[ij]<=mask)
   split+=int(len(top)+len(band)>b);cnt+=1
assert cnt==3780
np.testing.assert_allclose(x.f1,2*x.tp/(x.target+x.edges),atol=1e-13,rtol=0)
np.testing.assert_allclose(x.screen,x.hits/x.target,atol=1e-13,rtol=0)
assert (x.f1<=x.cap+1e-12).all() and (x.cap<=x.ceiling+1e-12).all()
assert len(r[['id','mask_sha256']].drop_duplicates())==895
print('PASS',cnt,'masks, receipts, caps, measurements. Split band records',split,'full X key check',X is not None)
if X:X.close()
