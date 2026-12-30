"""Cross-check metrics, model provenance and label semantics. No training."""
import numpy as np, csv,hashlib,zipfile,io,itertools,sys
from pathlib import Path



def load(s):return list(csv.DictReader(open(s,newline='')))
f=Path(sys.argv[1] if len(sys.argv)>1 else 'results')

ledger=load(f/'train_ledger.csv')+load(f/'test_ledger.csv')
old=load('prev15.csv')+load('prev16.csv')+load('prev17.csv')
assert len(ledger)==224 and len({r['xhash'] for r in ledger})==224
assert len({r['thash'] for r in ledger})==224
for key in ('xhash','thash'):
 assert {r[key] for r in ledger[:96]}=={r[key] for r in old if r.get('split')=='0'}
 assert not {r[key] for r in ledger[96:]}.intersection({r[key] for r in old})

rows=load(f/'graphs.csv')

from collections import defaultdict
second=defaultdict(list)
for a in load(f/'second.csv'):second[a['id'],a['method']].append(a)
assert len(rows)==128*24
truth_size=0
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
 if not s:continue
 truth_size+=T.sum()
 primary={a['method']:a for a in rows if a['id']==r['id']}
 assert len(primary)==24
 assert len({int(v['second']) for k,v in primary.items() if k.startswith('eq_')})==1
 for label,v in primary.items():
  tp=int(v['tp']);pred=int(v['pred'])
  assert abs(float(v['f1'])-2*tp/(pred+T.sum()))<1e-12
  assert abs(float(v['precision'])-tp/max(1,pred))<1e-12
  assert abs(float(v['recall'])-tp/T.sum())<1e-12
  if '_' in label:
   S=second[r['id'],label]
   assert len(S)==int(v['second'])==len({x['j'] for x in S})
   for x in S:assert T[int(x['i']),int(x['j'])]==int(x['hit'])
   assert sum(int(x['hit']) for x in S)==int(v['hits'])
   assert tp==int(primary['one']['tp'])+int(v['hits'])
   assert pred==int(primary['one']['pred'])+len(S)
print('PASS | 224 inputs and minimum-DAG target digests, all 3072 graph metric rows and every second decision. Test edges',truth_size)
# Independent line-intersection check. Maximize the best true score minus the best overall at all line crossings.
O=defaultdict(list)
for h in load(f/'options.csv'):O[h['id'],h['j']].append(h)
for r in load(f/'feasible.csv'):
 Q=O[r['id'],r['j']];u,v,y=[np.array([float(x[c]) for x in Q]) for c in ('static','hard','truth')]
 y=y>0
 for low,key in [(0,'reachable'),(.5,'upper_half')]:
  vals=[low,1.]
  for i,j in itertools.combinations(range(len(Q)),2):
   denom=(v[i]-u[i])-(v[j]-u[j])
   if denom!=0:
    t=(u[j]-u[i])/denom
    if low<t<1:vals.append(t)
  Z=u[None,:]+np.array(vals)[:,None]*(v-u)[None,:]
  feasible=y.any() and ((Z.max(1)-Z[:,y].max(1))<=1.01e-12).any()
  assert int(r[key])==int(feasible)
print('PASS | independent breakpoint check of both optimistic score-mixture certificates on',len(O),'destinations')
