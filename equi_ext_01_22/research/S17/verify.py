"""Cross-check metrics, model provenance and label semantics. No training."""
import numpy as np, csv,hashlib,zipfile,io,itertools,sys
from pathlib import Path



def load(s):return list(csv.DictReader(open(s,newline='')))
f=Path(sys.argv[1] if len(sys.argv)>1 else 'results')

ledger=load(f/'train_ledger.csv')+load(f/'test_ledger.csv')
old=load('prev15.csv')+load('prev16.csv')
assert len(ledger)==192 and len({r['xhash'] for r in ledger})==192
assert len({r['thash'] for r in ledger})==192
for key in ('xhash','thash'):
 assert {r[key] for r in ledger[:96]}=={r[key] for r in old if r['split']=='0'}
 assert not {r[key] for r in ledger[96:]}.intersection({r[key] for r in old})

rows=load(f/'graphs.csv')
bounds=load(f/'bounds.csv')
caps=load(f/'capacity.csv')
assert len(rows)==96*25
assert len({r['hhash'] for r in ledger})==192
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
 H=1+np.random.default_rng(np.random.SeedSequence([170628,s,d,n,m,rep])).pareto(1,(n//2,d))
 for h in range(d):
  for parent in np.flatnonzero(C[:,h]):H[:,h]=np.maximum(H[:,h],H[:,parent]*C[parent,h])
 assert hashlib.sha256(H[:,idx].tobytes()).hexdigest()==r['hhash']
 if not s:continue
 truth_size+=T.sum()
 primary={a['method']:a for a in rows if a['id']==r['id']}
 assert len(primary)==25
 eq={int(v['added']) for k,v in primary.items() if k.startswith('eq_')}
 assert eq=={d//4}
 for label,v in primary.items():
  tp=int(v['tp']);pred=int(v['pred'])
  assert abs(float(v['f1'])-2*tp/(pred+T.sum()))<1e-12
  assert abs(float(v['precision'])-tp/max(1,pred))<1e-12
  assert abs(float(v['recall'])-tp/T.sum())<1e-12
  assert pred-tp==int(v['fp']) and abs(float(v['fpd'])-(pred-tp)/d)<1e-12
  if '_' in label:
   assert tp==int(primary['base']['tp'])+int(v['hits'])
   assert pred==int(primary['base']['pred'])+int(v['added'])
 b=next(a for a in bounds if a['id']==r['id'])
 c=next(a for a in caps if a['id']==r['id'])
 assert sum(int(b[k]) for k in ['outside','illegal','not_positive','same_child','max_add'])==T.sum()-int(primary['base']['tp'])
 for k in ['1','2','10']:
  lim=int(c['cap_'+k])
  assert lim==int(c['hits_'+k])
  assert abs(float(c['upper_'+k])-2*(int(b['tp'])+lim)/(int(b['a'])+T.sum()+lim))<1e-12
print('PASS | 192 graphs: input, independent rows and minimum-target digests, no duplicated S15 or S16 test inputs')
print('PASS | 2400 metric rows, addition counts, 96 decompositions, 288 feasible bounds. Test edges',truth_size)
