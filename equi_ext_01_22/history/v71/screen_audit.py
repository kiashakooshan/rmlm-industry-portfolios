"""Development only. Run with -I using the two trusted, hash-checked originals."""
import sys,os,io,hashlib,tempfile,zipfile
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np,pandas as pd,joblib,networkx as nx
if not __debug__:raise ValueError("assertions required")
def archive(path,expected):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
 return zipfile.ZipFile(path)
b=archive(sys.argv[1],"67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe")
s=archive(sys.argv[2],"fd019ad1e3eabdb9b04a68d4d2ac84f8dce107344df4e497a990fafaf3afea93")
out=Path(sys.argv[3]);out.mkdir(exist_ok=False)
tmp=tempfile.TemporaryDirectory()
p=zipfile.ZipFile(io.BytesIO(s.read('pipeline.zip')))
Path(tmp.name,'pilot.py').write_bytes(p.read('pilot.py'))
sys.path.insert(0,tmp.name)
from pilot import features,scores,mask_top
model=joblib.load(io.BytesIO(zipfile.ZipFile(io.BytesIO(s.read('model.zip'))).read('models.joblib')))['context_HGB']
ledger=pd.read_csv(io.BytesIO(b.read('ledger.csv')))
roots=ledger[(ledger.partition=='development') & ledger.scenario.isin(['reference','small','weak'])]
assert len(roots)==54 and roots.id.is_unique and roots.groupby(['scenario','d','m']).size().eq(3).all()
rows=[]
for r in roots.itertuples():
 def read(name):
  data=b.read('development/'+r.id+'/'+name+'.csv')
  assert hashlib.sha256(data).hexdigest()==getattr(r,name+'_sha256')
  return np.loadtxt(io.BytesIO(data),delimiter=',')
 x=read('X'); d=r.d
 sc=scores(features(x),{'context_HGB':model})
 # Target labels below are used only to score masks
 y=read('minimal').astype(bool);g=read('truth').astype(bool)
 assert g.sum()==r.m*d and (y<=g).all()
 def closure(a):
  G=nx.from_numpy_array(a,create_using=nx.DiGraph)
  return nx.to_numpy_array(nx.transitive_closure_dag(G),nodelist=range(d),dtype=bool)
 reach=closure(y);assert np.array_equal(reach,closure(g))
 ij=np.triu_indices(d,1)
 hit=(y|y.T)[ij];path=(reach|reach.T)[ij]&~hit;other=~(hit|path);T=hit.sum()
 shared=other & (reach.T @ reach)[ij];disjoint=other & ~shared
 for name in ['context_HGB','CTS']:
  a=sc[name];v=np.maximum(a,a.T)[ij]
  for mult in [1,2,4,5,8]:
   B=mult*d;cut=np.sort(v)[-B];high=v>cut+1e-12;band=np.abs(v-cut)<=1e-12
   keep=mask_top(a,B)[ij]
   assert np.array_equal(keep,high|band)
   # Diagnostic of expected allocations under a uniform draw from the boundary.
   weight=high.astype(float)+band*(B-high.sum())/band.sum()
   assert np.isclose(weight.sum(),B)
   H=(keep&hit).sum()
   rows.append(dict(id=r.id,scenario=r.scenario,d=d,m=int(r.m),budget_d=mult,method=name,
     target=T,nominal=B,actual=keep.sum(),hits=H,path_only=(keep&path).sum(),incomparable=(keep&other).sum(),
     recall=H/T,ceiling=2*H/(T+H),equal_count_recall=weight[hit].sum()/T,
     equal_hits=weight[hit].sum(),equal_path=weight[path].sum(),equal_other=weight[other].sum(),
     equal_shared=weight[shared].sum(),equal_disjoint=weight[disjoint].sum(),path_total=path.sum(),excess=keep.sum()-B))
df=pd.DataFrame(rows);assert len(df)==540 and (df.hits+df.path_only+df.incomparable==df.actual).all()
assert np.allclose(df.equal_hits+df.equal_path+df.equal_shared+df.equal_disjoint,df.nominal)
df.to_csv(out/'per_graph.csv',index=False)
keys=['id','scenario','d','m','budget_d']
u,v=(df.query('method==@k').set_index(keys).drop(columns='method').sort_index() for k in ['context_HGB','CTS'])
assert u.index.equals(v.index)
diff=(u-v).reset_index()
diff.to_csv(out/'paired.csv',index=False)
df.groupby(['m','budget_d','method']).mean(numeric_only=True).to_csv(out/'means.csv')
diff.groupby(['m','budget_d']).mean(numeric_only=True).to_csv(out/'gaps.csv')
diff.groupby(['scenario','d','m','budget_d']).mean(numeric_only=True).to_csv(out/'cells.csv')
print(df.groupby(['m','budget_d','method'])[['recall','equal_count_recall','actual','excess']].mean())
print(diff.groupby(['m','budget_d'])[['recall','equal_count_recall','equal_hits','equal_path','equal_other']].mean().to_string())
print(diff[diff.budget_d==5].groupby(['m','d'])[['equal_hits','equal_path','equal_other']].sum())
print(diff[diff.budget_d==5].groupby(['m','scenario'])[['equal_hits','equal_path','equal_shared','equal_disjoint']].mean().to_string())
print('PASS',len(roots),len(rows))
tmp.cleanup()
