"""NumPy / scipy check on exported tables. Does not read the fitted model."""
import sys,hashlib,csv,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binom
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def index(rows):
 result=defaultdict(list)
 for r in rows:result[r['id']].append(r)
 return result
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
dest=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
seen=set()
for k in [15,16,17,18]:
 for r in read('prev%d.csv'%k):seen.update([r['xhash'],r['thash']])
for pilot in [False,True]:
 out=dest/'pilot' if pilot else dest
 ledger=read(out/'ledger.csv' if pilot else 'train.csv')
 graphs=index(read(out/'graphs.csv'));nodes=index(read(out/'nodes.csv'));front=index(read(out/'frontier.csv'))
 if pilot:stress=index(read(out/'stress.csv'))
 assert len(ledger)==len(graphs)==len(nodes)==len(front)==(128 if pilot else 96)
 for r in ledger:
  gid=r['id'];key=list(map(int,gid.split('_')));ns,s,d,n,m,rep=key
  assert (ns,s)==((190628,1) if pilot else (150627,0))
  rng=np.random.default_rng(np.random.SeedSequence(key))
  i,j=np.triu_indices(d,1);u=rng.choice(len(i),m*d,replace=False)
  C=np.zeros((d,d));C[i[u],j[u]]=rng.uniform(.35,.85,len(u))
  Z=1+rng.pareto(1,(n,d));idx=rng.permutation(d)
  B=np.maximum(C,np.eye(d))
  for h in range(d):B=np.maximum(B,B[:,h,None]*B[h,None,:])
  X=Z.copy()
  for h in range(d):
   for parent in np.flatnonzero(C[:,h]):X[:,h]=np.maximum(X[:,h],X[:,parent]*C[parent,h])
  assert np.allclose(X,np.column_stack([(Z*B[:,h]).max(1) for h in range(d)]))
  np.fill_diagonal(B,0);alt=np.zeros_like(B)
  for h in range(d):alt=np.maximum(alt,B[:,h,None]*B[h,None,:])
  T=(C>alt)[np.ix_(idx,idx)]
  assert sha(X[:,idx])==r['xhash'] and sha(T)==r['thash']
  if pilot:
   assert r['xhash'] not in seen and r['thash'] not in seen
   seen.update([r['xhash'],r['thash']])
  assert len(nodes[gid])==d and len(graphs[gid])==4 and len(front[gid])==6*d
  truth=T.sum()
  for a in graphs[gid]+(stress[gid] if pilot else []):
   tp=int(a['tp']);pred=int(a['pred'])
   assert truth==int(a['truth']) and abs(2*tp/(truth+pred)-float(a['f1']))<1e-12
   assert abs(tp/truth-float(a['recall']))<1e-12 and abs(tp/max(1,pred)-float(a['precision']))<1e-12
  for a in graphs[gid]:
   method=a['method'];lst=front[gid]
   selected={(int(x['i']),int(x['j'])) for x in lst if int(x[method])}
   assert len(selected)==2*d and all((j,i) in selected for i,j in selected)
   assert all(int(x['truth'])==T[int(x['i']),int(x['j'])] for x in lst)
   assert sum(T[i,j] for i,j in selected)==int(a['reserve_hits'])
   assert abs((int(a['initial_hits'])+int(a['reserve_hits']))/truth-float(a['mask_recall']))<1e-12
   if method!='random':
    scores={(int(x['i']),int(x['j'])):float(x[method+'_score']) for x in lst}
    assert min(max(scores[i,j],scores[j,i]) for i,j in selected)>=max(scores[k] for k in scores if k not in selected)-2.01e-12
  for v in nodes[gid]:
   j=int(v['j'])
   assert int(v['true_frontier'])==sum(int(x['truth']) for x in front[gid] if int(x['j'])==j)
   for a,miss in [('parent','missing'),('mask','outside')]:
    c=int(v[a+'_count'])
    if int(v[miss])==0:assert c<=sum(Z[:,idx[j]]>4)
    prob=binom.sf(c-1,n,.25)
    assert abs(prob-float(v[a+'_p']))<1e-12 and (prob<=.05/d)==int(v[a+'_flag'])
 print('PASS',len(ledger),'graphs',sum(map(len,nodes.values())),'nodes',sum(map(len,front.values())),'directed reserve rows, target reconstruction, counts, metrics, budget, top scores and raw null bound')
