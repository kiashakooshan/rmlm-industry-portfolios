"""Read truth only after the public-panel prediction pass. Independent adjacency accounting."""
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
import sys,io,zipfile,hashlib
from sklearn.metrics import f1_score
if not __debug__: raise RuntimeError('Assertions required')
B=zipfile.ZipFile(sys.argv[1]);base=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
P=pd.read_csv(base/'panel.csv').set_index('id')
L=pd.read_csv(B.open('ledger.csv')).set_index('id')
assert len(P)==108 and P.partition.isin(['development','validation']).all()
assert P.scenario.isin(['reference','weak','small']).all() and P.groupby(['partition','d','m','scenario']).size().eq(3).all()
R=pd.read_csv(base/'receipts.csv.gz',keep_default_na=False)
assert len(R)==3780 and not R.duplicated(['id','arm','salt']).any()
Y=np.load(base/'predictions.npz',allow_pickle=False)
def truth(i,kind):
 key=P.loc[i,'partition']+'/'+i+'/'+kind+'.csv';raw=B.read(key)
 assert sha(raw)==L.loc[i,kind+'_sha256']
 return np.loadtxt(io.BytesIO(raw),delimiter=',').astype(bool)
rows=[]
for i,df in R.groupby('id'):
 p=P.loc[i];d=int(p.d);ij=np.triu_indices(d,1)
 M=truth(i,'minimal');G=truth(i,'truth');T=int(M.sum())
 assert M.shape==(d,d) and np.all(M<=G) and not (M&M.T).any()
 for r in df.itertuples():
  tag=i+'__'+r.arm+'_'+str(r.salt)
  U=np.zeros_like(M);U[ij]=np.unpackbits(Y[tag+'_m'],count=len(ij[0]));U=U|U.T
  A=np.unpackbits(Y[tag+'_a'],count=d*d).astype(bool).reshape(d,d)
  assert sha(U.tobytes())==r.mask_sha256 and sha(A.tobytes())==r.prediction_sha256
  assert U.sum()==2*r.budget==10*d and np.all(A<=U) and A.sum(0).max()<=10
  assert nx.is_directed_acyclic_graph(nx.from_numpy_array(A,create_using=nx.DiGraph))
  H=int((M&U).sum());C=np.minimum((M&U).sum(0),10).sum()
  a=int(A.sum());t=int((M&A).sum());rev=int((M&A.T).sum())
  f=2*t/(T+a);shd=T+a-2*t-rev
  assert t<=C<=H<=T and abs(f-f1_score(M.ravel(),A.ravel()))<1e-13
  assert shd==rev+np.count_nonzero((M|M.T)^(A|A.T))//2
  rows.append(dict(id=i,partition=p.partition,scenario=p.scenario,d=d,n=p.n,m=int(p.m),arm=r.arm,salt=r.salt,budget=r.budget,
    target=T,hits=H,screen=H/T,cap=2*C/(T+C),ceiling=2*H/(T+H),edges=a,tp=t,reversed=rev,
    precision=t/max(1,a),recall=t/T,f1=f,shd=shd,gen_f1=2*(G&A).sum()/(G.sum()+a),
    tie_cut=int(r.band>r.needed),tie_stop=r.tie_stop,failure=int(bool(r.error))))
v=pd.DataFrame(rows)
v.to_csv(out/'per_graph.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('PASS 3780 masks and predictions, directed F1, reversals, cap, SHD')
print((v.query('salt==0').groupby(['partition','arm'])[['screen','f1','precision','recall','shd','tie_cut','tie_stop']].mean()).round(5).to_string())
print((v.query('salt==0').pivot_table(index=['partition','m'],columns='arm',values='f1')).round(5).to_string())
