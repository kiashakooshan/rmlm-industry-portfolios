from core import *
import pickle
from concurrent.futures import ProcessPoolExecutor
old={r['id']:r for f in ['prev15.csv','prev16.csv','prev17.csv'] for r in csv.DictReader(open(f))}
def one(arg):
 split,d,n,m,rep=arg;key=[180628 if split else 150627,*arg];gid='_'.join(map(str,key))
 X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
 xh,th=sha(X.tobytes()),sha(T.tobytes())
 if split:assert all(xh!=r['xhash'] and th!=r['thash'] for r in old.values())
 else:assert old[gid]['xhash']==xh and old[gid]['thash']==th
 a=infer(X,key);z,b,P=a['pre']
 a['y']=np.array([T[i,j] for i,j in a['edges']],bool);a['T']=T
 a['F']=a['F'][:,list(range(47))+[48]]
 if not split:assert len(a['y'])==int(old[gid]['candidates'])
 a['meta']=dict(id=gid,d=d,n=n,m=m,rep=rep,xhash=xh,thash=th,ncand=len(a['y']),pos=a['y'].sum(),tie=int(a['tie']))
 if split:
  a['ref'],ft,_=solve(z,b,P,a['mask'],.125 if n==64 else .375)
  a['meta']['fit_tie']=int(ft)
 # keep only columns of P used by the local conditional proposals
 a['pre']=(z,b,[{int(i):P[j,i].copy() for i in np.flatnonzero(a['mask'][:,j])} for j in range(d)])
 return a
def cache(split):
 with open(out/('cache%d'%split),'rb') as f:return pickle.load(f)
if __name__=='__main__':
 split=int(sys.argv[1])
 if split:assert (out/'choices.json').exists()
 tasks=list(itertools.product([split],([32,64] if split else [32,48]),[64,192],[2,4],range(16 if split else 12)))
 with ProcessPoolExecutor(max_workers=4) as pool:L=list(pool.map(one,tasks,chunksize=1))
 for f in ['xhash','thash']:assert len({q['meta'][f] for q in L})==len(tasks)
 write(('test' if split else 'train')+'_ledger.csv',[q['meta'] for q in L])
 with open(out/('cache%d'%split),'wb') as f:pickle.dump(L,f)
 print('done',split,flush=True)
