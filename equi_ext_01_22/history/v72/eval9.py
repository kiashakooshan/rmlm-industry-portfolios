"""Evaluate completed score arrays on public minimum-DAG labels only."""
from pathlib import Path
import os,sys,hashlib,io,zipfile,json
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.sparse.csgraph import shortest_path
if not __debug__:raise RuntimeError('assertions required')
sha=lambda x:hashlib.sha256(x).hexdigest()
assert sha(Path(sys.argv[1]).read_bytes())=='67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe'
B=zipfile.ZipFile(sys.argv[1]);w=Path(sys.argv[2]);dest=Path(sys.argv[3]);dest.mkdir(exist_ok=True)
L=pd.read_csv(B.open('ledger.csv')).set_index('id')
order=pd.read_csv(w/'order.csv')
def cut(v,k):
 c=np.partition(v,-k)[-k];mask=v>=c-1e-12;hi=v>c+1e-12;band=mask&~hi
 f=hi.astype(float)+band*((k-hi.sum())/band.sum())
 assert abs(f.sum()-k)<1e-8
 return mask,f
def auc(v,a,b):
 x=v[a];y=np.sort(v[b]);assert len(x) and len(y)
 return (y.searchsorted(x,'left')+y.searchsorted(x,'right')).mean()/(2*len(y))
def AP(v,D):
 order=np.argsort(-v);a=v[order];last=np.r_[np.where(np.diff(a)!=0)[0],len(a)-1]
 t=D[order].cumsum()[last]
 return (np.diff(np.r_[0,t])*t/(last+1)).sum()/D.sum()
graphs=[];s=0
for r in order.itertuples():
 assert r.partition in ['development','validation'] and r.scenario in ['reference','weak','small']
 d=r.d;raw=B.read(f'{r.partition}/{r.id}/minimal.csv')
 assert sha(raw)==L.loc[r.id].minimal_sha256
 y=np.loadtxt(io.BytesIO(raw),delimiter=',')
 path=np.isfinite(shortest_path(y,directed=True,unweighted=True))&~np.eye(d,dtype=bool)
 assert not (path&path.T).any()
 ij=np.triu_indices(d,1);D=(y+y.T)[ij]>0;I=(path|path.T)[ij]&~D
 C=(path.astype(int).T@path>0)[ij]&~(D|I)
 assert D.sum()==y.sum() and I.any() and C.any()
 graphs.append((r,s,s+len(D),D,I,C));s+=len(D)
rows=[]
for name in json.loads((w/'design.json').read_text())['arms']:
 if not (w/(name+'.npy')).exists():continue
 z=np.load(w/(name+'.npy'),allow_pickle=False);assert len(z)==s
 for r,i,j,D,I,C in graphs:
  v=z[i:j];d=r.d;mask,f=cut(v,5*d);_,h=cut(v[~D],d)
  extra={f'r{k}':cut(v,k*d)[0][D].mean() for k in [1,2,4,8]}
  rows.append(dict(arm=name,partition=r.partition,m=int(r.m),scenario=r.scenario,d=d,id=r.id,recall=mask[D].mean(),equal=f[D].mean(),actual=mask.sum(),AP=AP(v,D),aucDC=auc(v,D,C),aucDI=auc(v,D,I),negC=h[C[~D]].sum()/d,negI=h[I[~D]].sum()/d,**extra))
t=pd.DataFrame(rows)
t.to_csv(dest/'metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
t.groupby(['partition','m','arm']).mean(numeric_only=True).reset_index().to_csv(dest/'means.csv',index=False)
print(t.query("partition=='development' and m==4").groupby('arm')[['recall','AP','aucDC','aucDI','negC']].mean().to_string())
assert len(t)==88*108
if len(t)==88*108:
 a=pd.read_csv(w/'receipts.csv')
 assert a.arm.nunique()==88
 for r in a.itertuples():
  assert sha(np.load(w/(r.arm+'.npy'),allow_pickle=False).tobytes())==r.scores_sha256
 for f in ['order.csv','receipts.csv','design.json']:(dest/f).write_bytes((w/f).read_bytes())
 print('PASS: verified all refit score digests and graph metrics')
