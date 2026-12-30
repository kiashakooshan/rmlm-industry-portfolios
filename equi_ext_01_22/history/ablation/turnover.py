"""Separate cross-check with native 5d masks and graph ancestry sets."""
import sys,io,hashlib,zipfile
import networkx as nx,numpy as np,pandas as pd
from pathlib import Path
if not __debug__:raise RuntimeError('asserts required')
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()=='67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe'
b=zipfile.ZipFile(sys.argv[1]);out=Path(sys.argv[2])
x=pd.read_csv(out/'screen.csv').query('b==5')
s=np.load(out/'scores.npz',allow_pickle=False)
rows=[]
for id,t in x.groupby('id'):
 assert id.startswith('development_')
 M=np.loadtxt(io.BytesIO(b.read('development/'+id+'/minimal.csv')),delimiter=',')
 g=nx.from_numpy_array(M,create_using=nx.DiGraph)
 assert nx.is_directed_acyclic_graph(g)
 d=len(g);anc=[nx.ancestors(g,j) for j in g];categories=['hits','indirect','common','other']
 kind=np.array([0 if g.has_edge(i,j) or g.has_edge(j,i) else 1 if i in anc[j] or j in anc[i] else 2 if anc[i]&anc[j] else 3 for i in g for j in range(i+1,d)])
 masks={}
 for r in t.itertuples():
  v=s[id+'__'+r.method];cut=sorted(v,reverse=True)[5*d-1]
  a=v>=cut-1e-12;masks[r.method]=a
  assert a.sum()==r.actual
  for j,name in enumerate(categories):
   assert (a&(kind==j)).sum()==getattr(r,'actual_'+name)
 f=masks['full44'];a=masks['minus3']
 assert f.sum()==a.sum()==5*d
 rec=dict(id=id,m=r.m,d=d,scenario=r.scenario)
 for j,name in enumerate(categories):
  for side,mask in [('full_only',f&~a),('minus_only',a&~f),('both',a&f)]:
   rec[name+'_'+side]=int((mask&(kind==j)).sum())
 rows.append(rec)
z=pd.DataFrame(rows)
z.to_csv(out/'turnover.csv',index=False)
print(z.groupby('m').sum(numeric_only=True).T)
print('PASS 270 native masks checked across all categories')
