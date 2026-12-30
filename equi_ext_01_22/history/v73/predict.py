"""Public X-only pass. Linux fork, one numerical thread per worker."""
import os,sys,hashlib,io,zipfile,json,tempfile,multiprocessing as mp,time
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import numpy as np,pandas as pd,joblib,networkx as nx
from scipy.stats import rankdata
from scipy.special import expit
if not __debug__:raise RuntimeError('assertions required')
sha=lambda b:hashlib.sha256(b).hexdigest()
B,S,dest=map(Path,sys.argv[1:4]);dest.mkdir(exist_ok=True)
assert sha(B.read_bytes())=='67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe'
assert sha(S.read_bytes())=='fd019ad1e3eabdb9b04a68d4d2ac84f8dce107344df4e497a990fafaf3afea93'
tmp=tempfile.TemporaryDirectory()
with zipfile.ZipFile(S) as z:
 with zipfile.ZipFile(io.BytesIO(z.read('pipeline.zip'))) as p:
  for file,h in [('pilot.py','9d500881a94c4c6b044e9cb898ab8be305288ba0b72a085509ff7411f72d92ca'),('decoder.py','2e09482743f4c8bb00d543ae65b3fe2058d473273d4af80baef82c609f0dcb33')]:
   raw=p.read(file);assert sha(raw)==h;Path(tmp.name,file).write_bytes(raw)
 with zipfile.ZipFile(io.BytesIO(z.read('model.zip'))) as q:
  frozen=q.read('models.joblib');assert sha(frozen)=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
sys.path.insert(0,tmp.name)
import pilot,decoder
models=joblib.load(io.BytesIO(frozen))
M={k:models[k] for k in ['context_HGB','context_LR']}
sc,lr,nf=M['context_LR'];assert nf==M['context_HGB'][2]==44 and lr.C==1 and lr.n_iter_.max()<lr.max_iter
print('design',sha(Path(__file__).with_name('design.md').read_bytes()),'model',sha(frozen),'LR iters',lr.n_iter_,flush=True)
with zipfile.ZipFile(B) as z:
 L=pd.read_csv(z.open('ledger.csv'))
L=L[L.partition.isin(['development','validation']) & L.scenario.isin(['reference','weak','small'])]
assert len(L)==L.X_sha256.nunique()==108 and L.groupby(['partition','scenario','d','m']).size().eq(3).all()
arms=['HGB','LR','Spearman','Partial','CTS','SignedR','SignedP']
def select(v,d,keys,ij,salt):
 b=5*d;c=np.partition(v,-b)[-b];mask=v>c+1e-12
 band=np.flatnonzero(np.abs(v-c)<=1e-12);need=b-int(mask.sum())
 assert 0<need<=len(band)
 if need==len(band):mask[band]=True
 else:
  def key(t):
   a,b=sorted([keys[ij[0][t]],keys[ij[1][t]]])
   return hashlib.sha256(b'EQUI73'+bytes([salt])+a+b).digest()
  k=[key(t) for t in band];assert len(set(k))==len(k)
  mask[band[np.argsort(np.array([a.hex() for a in k]))[:need]]]=True
 assert mask.sum()==b
 m=np.zeros((d,d),bool);m[ij]=mask
 return m|m.T,len(band),int(need)
def work(r):
 x=np.loadtxt(io.BytesIO(r['raw']),delimiter=',')
 n,d=x.shape;assert (n,d)==(r['n'],r['d']) and np.isfinite(x).all()
 keys=[hashlib.sha256(x[:,j].astype('<f8').tobytes()).digest() for j in range(d)];assert len(set(keys))==d
 f=pilot.features(x);s=pilot.scores(f,M)
 R=f[1][:,:,12];P=f[1][:,:,15]
 rks=rankdata(x,axis=0)
 rankcorr=np.corrcoef(rks.T);logcorr=np.corrcoef(np.log(n/(1+n-rks)).T)
 def part(c):
  inv=np.linalg.solve(c+.1*np.eye(d),np.eye(d));return -inv/np.sqrt(np.outer(inv.diagonal(),inv.diagonal()))
 np.testing.assert_allclose(R,rankcorr,atol=1e-12,rtol=0)
 off=~np.eye(d,dtype=bool)
 np.testing.assert_allclose(s['partial'][off],np.maximum(abs(part(rankcorr)),abs(part(logcorr)))[off],atol=1e-12,rtol=0)
 np.testing.assert_allclose(P[off],part(logcorr)[off],atol=1e-12,rtol=0)
 np.testing.assert_allclose(s['context_LR'][off],expit(((f[1][off]-sc.mean_)/sc.scale_)@lr.coef_[0]+lr.intercept_[0]),atol=1e-12,rtol=0)
 z,b,p=decoder.prep(x);ij=np.triu_indices(d,1)
 raw=[s['context_HGB'],s['context_LR'],abs(R),s['partial'],s['CTS'],R,P]
 out=[];arrays={};cache={}
 for arm,score in zip(arms,raw):
  v=np.maximum(score,score.T)[ij];assert np.isfinite(v).all()
  arrays[arm]=v
  for salt in range(5):
   m,band,need=select(v,d,keys,ij,salt);key=m.tobytes()
   if key not in cache:
    err=''
    try:a,tie,obj=decoder.solve(z,b,p,m,1)
    except Exception as e:a=np.zeros_like(m);tie=False;err=repr(e)
    assert not a.diagonal().any() and np.all(a<=m) and a.sum(0).max()<=10 and nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph))
    cache[key]=(a,tie,err)
   a,tie,err=cache[key];tag=f'{arm}_{salt}'
   arrays[tag+'_m']=np.packbits(m[ij]);arrays[tag+'_a']=np.packbits(a)
   out.append([r['id'],arm,salt,int(m.sum()//2),band,need,int(tie),err,sha(m.tobytes()),sha(a.tobytes())])
 return r['id'],out,arrays,len(cache)
def items():
 with zipfile.ZipFile(B) as z:
  for r in L[['id','partition','d','n','X_sha256']].to_dict('records'):
   assert r['partition'] in ('development','validation')
   r['raw']=z.read(r['partition']+'/'+r['id']+'/X.csv')
   assert sha(r['raw'])==r['X_sha256']
   yield r
rows=[];store={};solves=0
with mp.get_context('fork').Pool(int(sys.argv[4])) as pool:
 for j,(id,rec,arr,count) in enumerate(pool.imap(work,items())):
  rows.extend(rec);solves+=count
  for k,v in arr.items():store[id+'__'+k]=v
  if j%12==11:print(j+1,'graphs',solves,'unique graph-mask solves',flush=True)
v=np.concatenate([store[i+'__HGB'] for i in L.id])
print('HGB score digest',sha(v.tobytes()))
assert sha(v.tobytes())=='7a2fe0351c44e6637d46dafcb6e4bc0ccc252c6508ea81d07e1ce3411966b926'
a=pd.DataFrame(rows,columns='id arm salt budget band needed tie_stop error mask_sha256 prediction_sha256'.split())
a.to_csv(dest/'receipts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
L[['id','partition','d','n','m','scenario','X_sha256']].to_csv(dest/'panel.csv',index=False)
for name,cond in [('predictions',lambda k:k.endswith(('_m','_a'))),('scores',lambda k:not k.endswith(('_m','_a')))]:
 np.savez_compressed(dest/(name+'.npz'),**{k:v for k,v in store.items() if cond(k)})
print('PASS all scores, budgets, DAGs, cap and containment | failures',a.error.ne('').sum(),flush=True)
tmp.cleanup()
