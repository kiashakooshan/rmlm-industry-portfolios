"""Cross-check anchors against the preceding V7.1 ablation and ranks against sklearn."""
from pathlib import Path
import sys,hashlib,zipfile,io
import numpy as np,pandas as pd,networkx as nx
from sklearn.metrics import roc_auc_score,average_precision_score
if not __debug__: raise RuntimeError('assertions required')
data=Path(sys.argv[1]);work=Path(sys.argv[2]);prior=zipfile.ZipFile(sys.argv[3]);B=zipfile.ZipFile(sys.argv[4])
s=np.load(io.BytesIO(prior.read('data/scores.npz')),allow_pickle=False)
x=pd.read_csv(data/'metrics.csv.gz').set_index(['id','arm'])
assert len(x)==9504
n=0
for a,previous in [('s000','pair17'),('s511','base26'),('full44','full44')]:
 z=np.load(work/(a+'.npy'),allow_pickle=False)
 offset=0
 for r in pd.read_csv(data/'order.csv').itertuples():
  assert r.partition in ['development','validation']
  ix=np.triu_indices(r.d,1);v=z[offset:offset+len(ix[0])];offset+=len(v)
  if r.partition=='development':
   np.testing.assert_array_equal(s[r.id+'__'+previous],v);n+=1
  y=np.loadtxt(io.BytesIO(B.read(f'{r.partition}/{r.id}/minimal.csv')),delimiter=',')
  G=nx.from_numpy_array(y,create_using=nx.DiGraph)
  H=[nx.ancestors(G,i) for i in range(r.d)]
  D=(y+y.T)[ix]>0
  I=~D&np.asarray([i in H[j] or j in H[i] for i,j in zip(*ix)])
  C=~(D|I)&np.asarray([bool(H[i]&H[j]) for i,j in zip(*ix)])
  row=x.loc[(r.id,a)]
  vals=[average_precision_score(D,v)]+[roc_auc_score(D[D|b],v[D|b]) for b in [I,C]]
  np.testing.assert_allclose([row.AP,row.aucDI,row.aucDC],vals,rtol=0,atol=1e-12)
assert n==162
print('PASS: 162 archived development score vectors bit identical; 324 anchor rows verified with NetworkX and sklearn')
