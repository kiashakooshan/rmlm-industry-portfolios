"""Fresh matched ablations. No archived model or split is overwritten."""
import os,sys,io,hashlib,tempfile,zipfile,json,platform
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,scipy,joblib,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
if not __debug__:raise RuntimeError("asserts required")
sha=lambda x:hashlib.sha256(x).hexdigest()
def archive(path,digest):
 assert sha(Path(path).read_bytes())==digest
 return zipfile.ZipFile(path)
B=archive(sys.argv[1],'67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe')
S=archive(sys.argv[2],'fd019ad1e3eabdb9b04a68d4d2ac84f8dce107344df4e497a990fafaf3afea93')
Z=archive(sys.argv[3],'581b1226775d1c4e3e525df8e43b30d2e469f56aa3be1acbc057160258dff5c4')
out=Path(sys.argv[4]);out.mkdir(exist_ok=False)
for ln in Z.read('SHA256SUMS').decode().splitlines():
 h,name=ln.split();assert sha(Z.read(name))==h
pilot=zipfile.ZipFile(io.BytesIO(S.read('pipeline.zip'))).read('pilot.py')
assert Z.read('pilot.py')==pilot
tmp=tempfile.TemporaryDirectory();Path(tmp.name,'pilot.py').write_bytes(pilot);sys.path.insert(0,tmp.name)
from pilot import features,scores
frozen=zipfile.ZipFile(io.BytesIO(S.read('model.zip'))).read('models.joblib')
assert sha(frozen)=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
ref=joblib.load(io.BytesIO(frozen))['context_HGB']
ledger=pd.read_csv(B.open('ledger.csv'))
tr=ledger[ledger.partition=='train']
dv=ledger[(ledger.partition=='development')&ledger.scenario.isin(['reference','small','weak'])]
assert len(tr)==108 and len(dv)==54 and len(set(pd.concat([tr,dv]).X_sha256))==162
assert dv.groupby(['scenario','d','m']).size().eq(3).all()
seen=[]
def read(r,k):
 assert (r.partition,k) in [('train','X'),('train','truth'),('development','X')]
 name=r.partition+'/'+r.id+'/'+k+'.csv';a=B.read(name)
 assert sha(a)==getattr(r,k+'_sha256')
 seen.append((name,sha(a)));return np.loadtxt(io.BytesIO(a),delimiter=',')
def checked(x):
 f=features(x);a=f[1];d=x.shape[1]
 assert np.isfinite(a).all() and a.shape==(d,d,44)
 for n,k in [(0,29),(4,35),(17,41)]:
  z=a[:,:,n].copy();z=np.maximum(2*z-1,0) if k!=41 else z.clip(0)/(1+z.clip(0))
  np.fill_diagonal(z,0)
  # Independently check maxima of products of two outgoing scores
  for j in [0,d//2,d-1]:np.testing.assert_array_equal((z[:,[j]]*z).max(0),a[j,:,k])
 return f
cols={'full44':list(range(44)),'minus3':[j for j in range(44) if j not in (29,35,41)],'base26':list(range(26)),'pair17':list(range(14))+[20,21,22]}
settings=dict(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=42,early_stopping=False)
print('STACK',platform.python_version(),np.__version__,pd.__version__,scipy.__version__,sklearn.__version__,joblib.__version__)
X=[];y=[];w=[]
for r in tr.itertuples():
 m=~np.eye(r.d,dtype=bool);X.append(checked(read(r,'X'))[1][m]);y.append(read(r,'truth')[m].astype(bool));w.append(np.full(m.sum(),1/m.sum()))
X=np.concatenate(X);y=np.concatenate(y);w=np.concatenate(w);w/=w.mean()
assert X.shape==(458280,44) and y.sum()==15300
print('TRAIN',X.shape,y.sum(),sha(X.tobytes()),sha(y.tobytes()),sha(w.tobytes()))
models={};splits=[];info={}
for name,ids in cols.items():
 clf=HistGradientBoostingClassifier(**settings)
 assert ref[1].get_params()==clf.get_params()
 clf.fit(X if name=='full44' else np.ascontiguousarray(X[:,ids]),y,sample_weight=w)
 assert clf.n_iter_==70
 nodes=[t[0].nodes for t in clf._predictors]
 if name=='full44':
  assert len(ref[1]._predictors)==70
  np.testing.assert_array_equal(clf._baseline_prediction,ref[1]._baseline_prediction)
  for a,b in zip(nodes,ref[1]._predictors):np.testing.assert_array_equal(a,b[0].nodes)
  for a,b in zip(clf._bin_mapper.bin_thresholds_,ref[1]._bin_mapper.bin_thresholds_):np.testing.assert_array_equal(a,b)
  print('FULL MATCH frozen baseline, 70 node arrays and 44 bin vectors')
 counts=np.bincount([n['feature_idx'] for tree in nodes for n in tree if not n['is_leaf']],minlength=len(ids))
 splits.extend([(name,j,int(c)) for j,c in zip(ids,counts)])
 info[name]=dict(features=ids,node_sha256=sha(b''.join(a.tobytes() for a in nodes)))
 models[name]=clf
 print('FIT',name,len(ids),info[name]['node_sha256'])
del X,y,w
(out/'fits.json').write_text(json.dumps(dict(pilot_sha256=sha(pilot),frozen_joblib_sha256=sha(frozen),params=clf.get_params(),arms=info),indent=2))
pd.DataFrame(splits,columns=['method','original_index','splits']).to_csv(out/'splits.csv',index=False)
# Only score X. Save symmetric scores on lexicographically ordered unordered pairs.
store={};matched=0
for r in dv.itertuples():
 x=read(r,'X');f=checked(x);m=~np.eye(r.d,dtype=bool);ij=np.triu_indices(r.d,1)
 old=scores(f,{'ref':ref})
 for name,clf in models.items():
  a=np.zeros((r.d,r.d));a[m]=clf.predict_proba(np.ascontiguousarray(f[1][m][:,cols[name]]))[:,1]
  if name=='full44':
   np.testing.assert_array_equal(a,old['ref']);matched+=1
  store[r.id+'__'+name]=np.maximum(a,a.T)[ij]
 store[r.id+'__CTS']=np.maximum(old['CTS'],old['CTS'].T)[ij]
 # Test strictly pairwise columns against independently extracted two-column values.
 for j in (1,r.d-1):
  ff=features(x[:,[0,j]])[1]
  np.testing.assert_allclose(ff[0,1,cols['pair17']],f[1][0,j,cols['pair17']],atol=1e-12,rtol=0)
assert len(store)==270 and matched==54
np.savez_compressed(out/'scores.npz',**store)
pd.DataFrame(seen,columns=['member','sha256']).to_csv(out/'fit_inputs.csv',index=False)
print('PASS scores',len(store),'frozen directed score arrays matched',matched,'pair17 checks',2*len(dv))
tmp.cleanup()
