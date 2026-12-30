"""Cross-check metrics, model provenance and label semantics. No training."""
import numpy as np, csv,hashlib,zipfile,io,itertools,sys
from pathlib import Path
from src.original import prep
from scipy.stats import rankdata
import networkx as nx
def load(s):return list(csv.DictReader(open(s,newline='')))
f=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
ledger=load(f/'ledger.csv');rows=load(f/'per_graph.csv')
assert len(ledger)==176 and len(rows)==720
assert len(set(a['id'] for a in ledger))==176
assert sum(a['split']=='0' for a in ledger)==96
assert all(int(a['d']) not in {20,30,50,100} for a in ledger)
for r in ledger:
 seed=list(map(int,r['id'].split('_')));_,s,d,n,m,rep=seed
 rng=np.random.default_rng(np.random.SeedSequence(seed))
 i,j=np.triu_indices(d,1);u=rng.choice(len(i),m*d,replace=False)
 C=np.zeros((d,d));C[i[u],j[u]]=rng.uniform(.35,.85,len(u))
 Z=1+rng.pareto(1,(n,d));idx=rng.permutation(d)
 # independent closure and alternate path through arbitrary internal node
 B=np.maximum(C,np.eye(d))
 for h in range(d):B=np.maximum(B,B[:,h,None]*B[h,None,:])
 X=np.column_stack([(Z*B[:,h]).max(1) for h in range(d)])[:,idx]
 # different product association can change floating point bits
 V=Z.copy()
 for h in range(d):
  for parent in np.flatnonzero(C[:,h]):V[:,h]=np.maximum(V[:,h],V[:,parent]*C[parent,h])
 assert np.allclose(V[:,idx],X)
 assert hashlib.sha256(V[:,idx].tobytes()).hexdigest()==r['xhash']
 np.fill_diagonal(B,0)
 alt=np.zeros_like(B)
 for h in range(d):alt=np.maximum(alt,B[:,h,None]*B[h,None,:])
 T=(C>alt)[np.ix_(idx,idx)]
 assert hashlib.sha256(T.tobytes()).hexdigest()==r['thash']
 if s==0:continue
 matches=[a for a in rows if a['id']==r['id']]
 assert len(matches)==9
 base=next(a for a in matches if a['arm']=='base')
 for a in matches:
  tp=int(a['tp']);pred=int(a['pred'])
  assert abs(float(a['f1'])-2*tp/(pred+T.sum()))<1e-12
  assert abs(float(a['precision'])-tp/max(1,pred))<1e-12
  assert abs(float(a['recall'])-tp/T.sum())<1e-12
  if a['arm']!='half':
   assert pred==int(base['pred'])+int(a['added'])
   assert tp==int(base['tp'])+int(a['added_true'])
   assert int(a['added'])<=d
print('PASS: all 176 source and target hashes, 720 metric rows, addition counts')
