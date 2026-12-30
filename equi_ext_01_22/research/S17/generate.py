from core import *
import json,pickle
from concurrent.futures import ProcessPoolExecutor
old={r['id']:r for f in ['prev15.csv','prev16.csv'] for r in csv.DictReader(open(f))}
grid=[0,.125,.25,.375,.5,.75,1]
def simulate(key):
 ns,s,d,n,m,rep=key
 X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
 rng=np.random.default_rng(np.random.SeedSequence(key))
 i,j=np.triu_indices(d,1);u=rng.choice(len(i),m*d,replace=False)
 C=np.zeros((d,d));C[i[u],j[u]]=rng.uniform(.35,.85,len(u))
 rng.pareto(1,(n,d));idx=rng.permutation(d)
 H=1+np.random.default_rng(np.random.SeedSequence([170628,*key[1:]])).pareto(1,(n//2,d))
 for j in range(1,d):H[:,j]=np.maximum(H[:,j],(H[:,:j]*C[:j,j]).max(1))
 return X,H[:,idx],T
def transport(X,H):
 n,d=X.shape;q=1-n**(-.3)
 v=n/(n+1-rankdata(X,axis=0));cut=np.quantile(v,q,axis=0)
 vf=v[(v>cut).any(1)]
 r=np.column_stack([np.searchsorted(np.sort(X[:,j]),H[:,j],side='right') for j in range(d)]).clip(1,n)
 vh=n/(n+1-r);vh=vh[(vh>cut).any(1)]
 sf=(vf>1/(1-q)).sum(1).astype(float);sh=(vh>1/(1-q)).sum(1).astype(float)
 mu=sf.mean();sd=max(sf.std(ddof=1),1e-12)
 sf=(sf-mu)/sd;sh=(sh-mu)/sd
 z=np.log(vf);y=np.log(vh)
 b=np.maximum(np.quantile(z,.05,axis=0),sh[:,None]+np.quantile(z-sf[:,None],.05,axis=0))
 W=np.stack([np.quantile(z[:,j,None]-z,.05,axis=0) for j in range(d)])
 return y,b.T,y.T[None,:,:]+W[:,:,None]
def extend(a,X,H):
 z,b,P=transport(X,H);new=[]
 for i,j in a['edges']:
  ps=np.flatnonzero(a['A'][:,j]);B=b[j];y=z[:,j];p=P[j,i]
  f=np.maximum(B,P[j,ps].max(0)) if len(ps) else B
  c=np.abs(y-B).sum()+1e-12
  delta=np.abs(y-f)-np.abs(y-np.maximum(f,p))
  harm=np.maximum(-delta,0);excess=np.maximum(p-y,0)
  assert np.allclose(harm,np.maximum(0,p-y-np.abs(y-f)))
  empty=np.maximum(0,p-y-np.abs(y-B))
  new.append([delta.sum()/c,harm.sum()/c,empty.sum()/c,excess.sum()/c])
 return np.column_stack([a['F'][:,:47],a['F'][:,48],np.asarray(new).reshape(-1,4)]),len(z)
def one(arg):
 split,d,n,m,rep=arg;key=[170627 if split else 150627,*arg];gid='_'.join(map(str,key))
 X,H,T=simulate(key);xh,hh,th=[sha(x.tobytes()) for x in (X,H,T)]
 if split:assert all(xh!=r['xhash'] and th!=r['thash'] for r in old.values())
 else:assert old[gid]['xhash']==xh and old[gid]['thash']==th
 a=infer(X,key);pre=a.pop('pre')
 for l,v in zip(pre,transport(X,X)):np.testing.assert_allclose(l,v,atol=1e-12)
 a['F'],k=extend(a,X,H)
 a['fitpen'],ft,_=solve(*pre,a['mask'],.125 if n==64 else .375)
 a['y']=np.array([T[i,j] for i,j in a['edges']],bool);a['T']=T
 if not split:assert len(a['y'])==int(old[gid]['candidates'])
 a['meta']=dict(id=gid,d=d,n=n,m=m,rep=rep,xhash=xh,hhash=hh,thash=th,k_hold=k,ncand=len(a['y']),pos=a['y'].sum(),tie=int(a['tie']),fit_tie=int(ft))
 D=np.vstack([X,H]);S=model.predict_proba(features(D)[1].reshape(-1,44))[:,1].reshape(d,d);np.fill_diagonal(S,0)
 M=exact_mask(S,D,5*d);assert M.sum()==10*d
 pr=prep(D);a['allmask']=M;a['all']={};a['ties']={}
 for gamma in (grid if not split else sorted({1,choices['gamma'][str(n)]})):
  A,t,_=solve(*pr,M,gamma);a['all'][gamma]=A;a['ties'][gamma]=t
 return a
def cache(split):
 with open(out/('cache%d'%split),'rb') as f:return pickle.load(f)
if __name__=='__main__':
 split=int(sys.argv[1])
 if split:choices=json.loads((out/'choices.json').read_text())
 tasks=list(itertools.product([split],([32,64] if split else [32,48]),[64,192],[2,4],range(12)))
 with ProcessPoolExecutor(max_workers=4) as pool:
  L=list(pool.map(one,tasks,chunksize=1))
 for f in ['xhash','hhash','thash']:assert len({q['meta'][f] for q in L})==96
 write(('test' if split else 'train')+'_ledger.csv',[q['meta'] for q in L])
 with open(out/('cache%d'%split),'wb') as f:pickle.dump(L,f)
 print('done',split,flush=True)
