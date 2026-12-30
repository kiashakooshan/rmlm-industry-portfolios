from core import *
from concurrent.futures import ProcessPoolExecutor
import pickle,json
old={r['id']:r for r in csv.DictReader(open('previous.csv'))}
def one(arg):
 split,d,n,m,rep=arg;key=[160627 if split else 150627,*arg];gid='_'.join(map(str,key))
 X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
 xh=sha(X.tobytes());th=sha(T.tobytes())
 if split:
  assert all(xh!=r['xhash'] and th!=r['thash'] for r in old.values())
 else:assert old[gid]['xhash']==xh and old[gid]['thash']==th
 a=infer(X,key);z,b,P=a.pop('pre')
 k=len(z)
 assert a['mask'].sum()==10*d
 assert np.allclose(a['F'][:,51]+a['F'][:,52],a['F'][:,63],atol=1e-14,rtol=0)
 a['meta']=dict(id=gid,split=split,d=d,n=n,m=m,rep=rep,xhash=xh,thash=th,tie=int(a['tie']))
 a['y']=np.array([T[i,j] for i,j in a['edges']],bool)
 if not split:assert len(a['y'])==int(old[gid]['candidates']) and a['y'].sum()==int(old[gid]['positives'])
 a['T']=T;a['restart']={}
 for h in (range(11) if not split else sorted(set(choices.values()))):
  gamma= (h-2)/8 if h>=2 else ((.25 if h==0 else .5)-1)*np.log(k)/(2*np.log(d))
  R,tie=(a['A'],a['tie']) if h==10 else solve(z,b,P,a['mask'],gamma)[:2]
  a['restart'][h]=(R,tie)
 return a
if __name__=='__main__':
 split=int(sys.argv[1]);choices={}
 if split:
  choices=json.loads((out/'choices.json').read_text())['restart']
 tasks=list(itertools.product([split],([32,64] if split else [32,48]),[64,192],[2,4],range(12)))
 with ProcessPoolExecutor(max_workers=4) as pool:
  L=list(pool.map(one,tasks,chunksize=1))
 assert len({g['meta']['xhash'] for g in L})==len({g['meta']['thash'] for g in L})==96
 write('test_ledger.csv' if split else 'train_ledger.csv',[dict(g['meta'],count=len(g['y']),true=g['y'].sum()) for g in L])
 # ephemeral local cache; never load caches from elsewhere
 with open(out/('cache%d'%split),'wb') as f:pickle.dump(L,f)
 print('done',split,len(L))
