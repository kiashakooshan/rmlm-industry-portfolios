"""Independently reconcile graph totals with archived development targets."""
import sys,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
root=Path(sys.argv[2]); df=pd.read_csv(root/'per_graph.csv')
assert len(df)==540 and not df.duplicated(['id','method','budget_d']).any()
z=zipfile.ZipFile(sys.argv[1])
for ident,a in df.groupby('id'):
 assert ident.startswith('development_')
 y=np.loadtxt(io.BytesIO(z.read('development/'+ident+'/minimal.csv')),delimiter=',')
 dist=shortest_path(csr_matrix(y),unweighted=True,directed=True)
 assert (a.target==y.sum()).all() and (a.path_total==((dist>1)&np.isfinite(dist)).sum()).all()
 for _,t in a.groupby('method'):
  t=t.sort_values('budget_d')
  assert (t.recall.diff().dropna()>=-1e-12).all() and (t.equal_count_recall.diff().dropna()>=-1e-12).all()
 assert np.allclose(a.equal_hits+a.equal_shared+a.equal_path+a.equal_disjoint,a.nominal)
 assert (a.equal_hits<=a.hits+1e-10).all() and (a.hits<=a.target).all()
a=pd.read_csv(root/'paired.csv').query('m==4 and budget_d==5')
assert len(a)==27 and (a.equal_hits>0).all() and (a.equal_shared<0).all()
print('PASS: counts, shortest paths, nested recall, fractional allocations and dense signs')
