"""Matched HGB refits, CPU Linux. Only training truth and public X here."""
from pathlib import Path
import os,sys,io,zipfile,hashlib,time,json,tempfile,platform,multiprocessing as mp
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,sklearn,scipy
from sklearn.ensemble import HistGradientBoostingClassifier
if not __debug__:raise RuntimeError("assertions required")
sha=lambda x:hashlib.sha256(x).hexdigest()
def z(path,h):
 assert sha(Path(path).read_bytes())==h
 return zipfile.ZipFile(path)
B=z(sys.argv[1],'67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe')
S=z(sys.argv[2],'fd019ad1e3eabdb9b04a68d4d2ac84f8dce107344df4e497a990fafaf3afea93')
out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
pipe=zipfile.ZipFile(io.BytesIO(S.read('pipeline.zip'))).read('pilot.py')
assert sha(pipe)=='9d500881a94c4c6b044e9cb898ab8be305288ba0b72a085509ff7411f72d92ca'
tmp=tempfile.TemporaryDirectory();Path(tmp.name,'pilot.py').write_bytes(pipe);sys.path.insert(0,tmp.name)
from pilot import features
L=pd.read_csv(B.open('ledger.csv'))
train=L[L.partition=='train']
test=L[L.partition.isin(['development','validation']) & L.scenario.isin(['reference','small','weak'])]
assert len(train)==108 and len(test)==108 and pd.concat([train,test]).X_sha256.nunique()==216
assert test.groupby(['partition','d','m','scenario']).size().eq(3).all()
def read(r,k):
 assert r.partition=='train' or (r.partition in ('development','validation') and k=='X')
 raw=B.read(r.partition+'/'+r.id+'/'+k+'.csv');assert sha(raw)==getattr(r,k+'_sha256')
 return np.loadtxt(io.BytesIO(raw),delimiter=',')
def extract(r):
 f=features(read(r,'X'))[1];assert np.isfinite(f).all() and f.shape==(r.d,r.d,44)
 np.testing.assert_array_equal(f[:,:,17]-f[:,:,18],f[:,:,19])
 m=~np.eye(r.d,dtype=bool)
 return f[m],m
print(platform.python_version(),sklearn.__version__,scipy.__version__,np.__version__,pd.__version__)
X=[];Y=[];W=[]
for r in train.itertuples():
 f,m=extract(r);X.append(f);Y.append(read(r,'truth')[m].astype(bool));W.append(np.full(m.sum(),1/m.sum()))
X=np.concatenate(X);Y=np.concatenate(Y);W=np.concatenate(W);W/=W.mean()
assert sha(X.tobytes())=='2e661cf41f7ec4962ccd70ca5816bad5e515f2481a6505d82abca89824738420'
assert sha(Y.tobytes())=='0dbd3889522a2ff308baf92dedf511fe4e686bb86ccda756f018abdb488027f9'
assert sha(W.tobytes())=='372e6b6607a34c3ce6c2cef7efa88067f9e5c65959a20ad578b7350b97f51227'
print('Training hashes match previous study',X.shape,Y.sum())
T=np.concatenate([extract(r)[0] for r in test.itertuples()])
ii=[];jj=[];off=0
for d in test.d:
 i,j=np.triu_indices(d,1);ii.extend(off+i*(d-1)+j-1);jj.extend(off+j*(d-1)+i);off+=d*(d-1)
assert off==len(T)
test[['partition','id','scenario','d','m','X_sha256']].to_csv(out/'order.csv',index=False)
P=[14,15,16];G=[17,18,19];C=[23,24,25];fixed=list(range(14))+[20,21,22]
arms={}
for k in range(512):
 parts=[(k>>j)&7 for j in [0,3,6]]
 if sum(v not in [0,7] for v in parts)<=1:
  arms[f's{k:03}']=sorted(fixed+[x for j,x in enumerate(P+G+C) if k&(1<<j)])
assert len(arms)==80
for name,drop in [('full44',[]),('noP',P),('noG',G),('noDerived',list(range(38,44))),('noGderived',G+list(range(38,44))),('noC',C),('noNine',P+G+C),('noNineDerived',P+G+C+list(range(38,44)))]:
 arms[name]=[j for j in range(44) if j not in drop]
settings=dict(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=42,early_stopping=False)
(out/'design.json').write_text(json.dumps(dict(arms=arms,settings=settings),indent=1))
check={'s000':'68fc5344c83cec9494b6bc74e2f7c4ced8364fd510c79f8168a3d71fa58d0aa4','s511':'44b341a147c3b1827ec59d7d2b3fe1ef69aa78408884970d3e1de183241a1b69','full44':'60dfc903fda0178ab8e2f44717d9bec5c870e16ca1dd217dbeea95a21c84c04a'}
def fit(a):
 t=time.time();ids=arms[a];clf=HistGradientBoostingClassifier(**settings)
 clf.fit(np.ascontiguousarray(X[:,ids]),Y,sample_weight=W);assert clf.n_iter_==70
 nodes=[p[0].nodes for p in clf._predictors]
 digest=sha(b''.join(n.tobytes() for n in nodes))
 assert a not in check or digest==check[a]
 sc=clf.predict_proba(np.ascontiguousarray(T[:,ids]))[:,1]
 v=np.maximum(sc[ii],sc[jj]);assert np.isfinite(v).all()
 np.save(out/(a+'.npy'),v)
 print(a,len(ids),round(time.time()-t,1),digest,flush=True)
 return (a,len(ids),digest,sha(v.tobytes()))
keys=sorted(arms,key=lambda a: (0 if a in check else 1 if a.startswith('s') and int(a[1:]).bit_count() in [1,8,3,6] and (int(a[1:]).bit_count() in [1,8] or int(a[1:])%7==0) else 2 if a.startswith('s') else 3))
with mp.get_context('fork').Pool(int(sys.argv[4])) as pool:rows=list(pool.imap_unordered(fit,keys))
pd.DataFrame(sorted(rows),columns=['arm','width','nodes_sha256','scores_sha256']).to_csv(out/'receipts.csv',index=False)
assert len(rows)==88
print('PASS 88 refits')
tmp.cleanup()
