"""Cross-check metrics, model provenance and label semantics. No training."""
import numpy as np, csv,hashlib,zipfile,io,itertools,sys
from pathlib import Path



def load(s):return list(csv.DictReader(open(s,newline='')))
f=Path(sys.argv[1] if len(sys.argv)>1 else 'results')

ledger=load(f/'train_ledger.csv')+load(f/'test_ledger.csv')
old=load('previous.csv')
assert len(ledger)==192 and len({r['xhash'] for r in ledger})==192
assert len({r['thash'] for r in ledger})==192
for key in ('xhash','thash'):
 assert {r[key] for r in ledger[:96]}=={r[key] for r in old if r['split']=='0'}
 assert not {r[key] for r in ledger[96:]}.intersection({r[key] for r in old})
rows=load(f/'evaluation.csv')
subs=load(f/'subsets.csv')
assert len(rows)==96*35 and len(subs)==96*64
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
 if s==0:continue
 truth_size+=int(T.sum())
 primary={a['method']:a for a in rows if a['id']==r['id']}
 subsets={int(a['method']):a for a in subs if a['id']==r['id']}
 assert len(primary)==35 and set(subsets)==set(range(64))
 base=primary['base']
 assert {int(v['added']) for k,v in primary.items() if k.startswith('equal_')}=={d//4}
 for a in list(primary.values())+list(subsets.values()):
  tp=int(a['tp']);pred=int(a['pred'])
  assert abs(float(a['f1'])-2*tp/(pred+T.sum()))<1e-12
  assert abs(float(a['precision'])-tp/max(1,pred))<1e-12
  assert abs(float(a['recall'])-tp/T.sum())<1e-12
  assert pred==int(base['pred'])+int(a['added'])-int(a['removed'])
  assert 0<=int(base['tp'])+int(a['hits'])-tp<=int(a['removed'])
  if a['method'] not in {'global','by_n'}:
   assert int(a['removed'])==0 and int(a['added'])<=d
 for u,v in [(0,'sg'),(63,'sga')]:
  assert all(subsets[u][c]==primary[v][c] for c in base if c!='method')
print('PASS | 192 input and target digests, no duplicated old test or training inputs among new test graphs')
print('PASS | 9504 metric rows including repeated endpoints, counts of additions and removals, matched budgets')
print('Minimum DAG directed edges across 96 test graphs',truth_size)
# Recheck mean Shapley values by explicitly walking all 720 permutations
means=np.array([np.mean([float(r['f1']) for r in subs if int(r['method'])==i]) for i in range(64)])
total=np.zeros(6)
for perm in itertools.permutations(range(6)):
 x=0
 for j in perm:
  y=x+(1<<j);total[j]+=means[y]-means[x];x=y
values=[float(v['pp']) for v in load(f/'attribution.csv') if v['kind']=='shapley' and v['metric']=='f1']
np.testing.assert_allclose(total/720*100,values,atol=1e-10)
print('PASS | all six F1 attributions validated by 720 permutations')
