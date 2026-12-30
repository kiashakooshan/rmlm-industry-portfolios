"""Post-hoc algebra check for LR. Hold the trained coefficients and all varying features fixed."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,zipfile,hashlib,io,tempfile,joblib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
if not __debug__:raise RuntimeError('assertions required')
sha=lambda b:hashlib.sha256(b).hexdigest()
B,S=map(zipfile.ZipFile,sys.argv[1:3]);p=Path(sys.argv[3]);t=tempfile.TemporaryDirectory()
f=zipfile.ZipFile(io.BytesIO(S.read('pipeline.zip'))).read('pilot.py')
assert sha(f)=='9d500881a94c4c6b044e9cb898ab8be305288ba0b72a085509ff7411f72d92ca'
Path(t.name,'pilot.py').write_bytes(f);sys.path.insert(0,t.name)
import pilot
raw=zipfile.ZipFile(io.BytesIO(S.read('model.zip'))).read('models.joblib')
assert sha(raw)=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
sc,lr,w=joblib.load(io.BytesIO(raw))['context_LR']
scores=np.load(p/'scores.npz',allow_pickle=False);panel=pd.read_csv(p/'panel.csv')
assert panel.partition.isin(['development','validation']).all() and len(panel)==108
err=[];n=0
for r in panel.itertuples():
 raw=B.read(r.partition+'/'+r.id+'/X.csv');assert sha(raw)==r.X_sha256
 x=np.loadtxt(io.BytesIO(raw),delimiter=',')
 c=pilot.features(x)[1].reshape(-1,44)
 assert (np.ptp(c[:,23:26],axis=0)==0).all()
 v=sc.transform(c);logit=lr.decision_function(v);v[:,23:26]=0
 alt=lr.decision_function(v);err.append(np.ptp(logit-alt))
 def vec(a):
  g=a.reshape(r.d,r.d)
  return np.maximum(g,g.T)[np.triu_indices(r.d,1)]
 ref=scores[r.id+'__LR']
 np.testing.assert_allclose(expit(vec(logit)),ref,atol=1e-12,rtol=0)
 top=lambda a:np.sort(np.argsort(-a)[:5*r.d])
 np.testing.assert_array_equal(top(vec(alt)),top(ref));n+=1
print('PASS unchanged top-5d LR masks',n,'/ 108, largest within-graph spread in logit shift',max(err))
t.cleanup()
