import hashlib,io,itertools,zipfile,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
root=Path(__file__).parent
archive=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'EQUI_EXT_Benchmark_II(1).zip'
rows=[]
with zipfile.ZipFile(archive) as z:
 ledger=pd.read_csv(io.BytesIO(z.read('ledger.csv')))
 subset=ledger[ledger.partition.isin(['development','validation']) & ledger.scenario.isin(['reference','small','weak'])]
 for r in subset.itertuples():
  pre=f'{r.partition}/{r.id}/'
  def load(name,dtype=float):
   b=z.read(pre+name+'.csv'); assert hashlib.sha256(b).hexdigest()==getattr(r,name+'_sha256');return np.loadtxt(io.BytesIO(b),delimiter=',',ndmin=2).astype(dtype)
  x=load('X');m=load('minimal',bool);n,d=x.shape;i,j=np.triu_indices(d,1);truth=(m|m.T)[i,j];rr=rankdata(x,axis=0);B=5*d
  hashes=[hashlib.sha256(np.asarray(x[:,c],dtype='<f8').tobytes()).digest() for c in range(d)]; assert len(set(hashes))==d
  keys=[hashlib.sha256(b'EQUI73'+b'\x00'+b''.join(sorted([hashes[a],hashes[b]]))).digest() for a,b in zip(i,j)]
  def evaluate(name,s):
   v=s[i,j]; cut=np.partition(v,-B)[-B]; hi=np.flatnonzero(v>cut+1e-12);mid=np.flatnonzero((v>=cut-1e-12)&(v<=cut+1e-12));sel=np.r_[hi,sorted(mid,key=lambda k:keys[k])[:B-len(hi)]];assert len(sel)==B
   rows.append(dict(id=r.id,split=r.partition,scenario=r.scenario,d=d,m=r.m,method=name,recall=truth[sel].sum()/truth.sum(),AP=average_precision_score(truth,v)))
  for name,v in [('rank',rr/(n+1)),('log_pareto',np.log(n/(n+1-rr))),('logit_as_printed',np.log(rr/(n+1-rr)))]:
   v=v-v.mean(0); v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12);c=v.T@v; p=np.linalg.inv(c+.1*np.eye(d));p=-p/np.sqrt(np.diag(p)[:,None]*np.diag(p)[None,:]);
   for stat,s in [('marginal',c),('partial',p)]:
    for sign,t in [('signed',s),('absolute',abs(s))]:evaluate(f'{name}_{stat}_{sign}',t)
a=pd.DataFrame(rows);assert len(a)==108*12;a.to_csv(root/'screen_audit.csv',index=False)
s=a.groupby(['split','method'])[['recall','AP']].mean();s.to_csv(root/'summary.csv');print(s.unstack(0).round(5).to_string())
print('\nBy density (recall):');print(a.groupby(['split','method','m']).recall.mean().unstack(['split','m']).round(5).to_string())
