"""V7.2 review checks. No training, decoding of benchmark data, or fresh graphs."""
import hashlib,sys,tempfile,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
if not __debug__: raise RuntimeError("Enable assertions")
B,S,A=map(zipfile.ZipFile,sys.argv[1:4])
tmp=tempfile.TemporaryDirectory()
with zipfile.ZipFile(io.BytesIO(S.read('pipeline.zip'))) as z:
    for file,h in [('pilot.py','9d500881a94c4c6b044e9cb898ab8be305288ba0b72a085509ff7411f72d92ca'),('decoder.py','2e09482743f4c8bb00d543ae65b3fe2058d473273d4af80baef82c609f0dcb33')]:
        src=z.read(file)
        assert hashlib.sha256(src).hexdigest()==h
        Path(tmp.name,file).write_bytes(src)
sys.path.insert(0,tmp.name)
from pilot import features,mask_top
from decoder import solve,metric
# A hand-built asymmetric chain 2 -> 0 -> 1. The child-row matrix is an
# adjacency fixture, NOT the path coefficient matrix A in the original article.
truth=np.array([[0,1,0],[0,0,0],[1,0,0]],bool)
childrow=np.array([[0,0,1],[1,0,0],[0,0,0]],bool)
assert np.array_equal(childrow.T,truth)
# Exercise actual parent indexing in solve with controlled costs.
Z=np.tile([2.,1.,0.],(10,1))
base=np.zeros_like(Z.T)
pred=np.zeros((3,3,len(Z)))
pred[0,2]=2;pred[1,0]=1
for p in (np.arange(3),np.array([1,2,0])):
    T=truth[np.ix_(p,p)]
    M=T|T.T
    Y,tied,_=solve(Z[:,p],base[p],pred[p][:,p],M,1)
    assert not tied and np.array_equal(T,Y)
    assert metric(T,Y)['f1']==1 and metric(T,Y.T)['f1']==0
    assert metric(T,Y.T)['shd']==2 and np.array_equal(M,Y.T|Y)
print('PASS orientation: current decoder/metric, asymmetric chain and relabeling. V6.3 not tested.')
L=pd.read_csv(B.open('ledger.csv')).query('partition=="train"')
assert len(L)==108
print('Training sample sizes:',sorted(set(L.n)))
err=[];same=0
for r in L.itertuples():
    raw=B.read(f'train/{r.id}/X.csv')
    assert hashlib.sha256(raw).hexdigest()==r.X_sha256
    x=np.loadtxt(io.BytesIO(raw),delimiter=',')
    n,d=x.shape
    assert np.all(np.diff(np.sort(x,axis=0),axis=0)>0)
    k=n-int(np.floor(.85*(n+1)))
    # One-sided Gnecco et al., equation 8, using the same k as CTS.
    R=rankdata(x,axis=0)
    W=x>np.sort(x,axis=0)[n-k-1]
    assert (W.sum(0)==k).all()
    G=W.astype(float).T@(R/n)/k
    cts=features(x)[2]
    err.append(np.max(abs(cts-(k*n/(n+1)*G+2)/(k+4))))
    same+=int(np.array_equal(mask_top(G,5*d),mask_top(cts,5*d)))
print('Matched-k CTC vs CTS | max absolute affine residual',max(err),'| identical masks',same,'/',len(L))
assert same==108 and max(err)<1e-12
D=pd.read_csv(A.open('screening_per_graph.csv')).pivot(index='id',columns='method',values='candidates')
extra=D.cts_decoder-D.learned_decoder
assert len(extra)==108 and extra.min()==0 and extra.sum()==195
print('Historical counts',D.sum().to_dict(),'| graphs with CTS extra',sum(extra>0),'| max',extra.max())
P=pd.read_csv(A.open('public_graphs.csv')).dropna(subset=['redundant'])
for q in (P,P[P.m==4],P[P.scenario.isin(['reference','small','weak']) & (P.m==4)]):
    print('Graphs',len(q),'| affected',sum(q.redundant>0),'| redundant edges',int(q.redundant.sum()),'of',q.generating.sum())
tmp.cleanup()
