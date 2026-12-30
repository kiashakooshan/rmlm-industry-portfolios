from study import *
from pathlib import Path
import core
def fresh(arg):
 d,n,m,rep=arg;key=[190628,1,d,n,m,rep]
 X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
 xh,th=sha(X.tobytes()),sha(T.tobytes())
 assert xh not in seenx and th not in seent
 return one(dict(id='_'.join(map(str,key)),xhash=xh,thash=th))
def stress(q):
 rows,nodes,fr=evaluate(q);X=q['X'];d=q['meta']['d'];n=q['meta']['n'];T=q['T']
 masks={'wide7':q['M']|q['R'],'hgb':q['K'],'full':q['M']|budget(q,q['full']),'control':q['M']|budget(q,q['control'])}
 pr=prep(X);extra=[]
 for lab,M in masks.items():
  g=1. if lab=='wide7' else (.125 if n==64 else .375)
  A,tie,_=solve(*pr,M,g)
  assert (A<=M).all() and A.sum(0).max()<=10;reach(A)
  extra.append(dict(**q['meta'],method=lab,gamma=g,**metrics(T,A),tie=int(tie),truth=T.sum(),mask_recall=(M&T).sum()/T.sum()))
 return rows,nodes,fr,extra
if __name__=='__main__':
 old=[r for k in [15,16,17,18] for r in csv.DictReader(open('prev%d.csv'%k))]
 seenx={r['xhash'] for r in old};seent={r['thash'] for r in old}
 L=cache()
 assert len(L)==96 and all(q['meta']['id'].startswith('150627_0_') for q in L)
 models=[(('child_' if k=='child' else '')+name,fit(L,k,i)) for k in ['pairs','child'] for i,name in enumerate(['control','full'])]
 args=list(itertools.product([32,64],[64,192],[2,4],range(16)))
 with ProcessPoolExecutor(max_workers=4) as p:V=list(p.map(fresh,args))
 assert len({sha(q['X'].tobytes()) for q in V})==len({sha(q['T'].tobytes()) for q in V})==128
 for q in V:
  for key,fn in models:q[key]=fn(q)
 dest=out/'pilot';dest.mkdir(exist_ok=True)
 core.out=dest
 write('ledger.csv',[dict(**q['meta'],xhash=sha(q['X'].tobytes()),thash=sha(q['T'].tobytes())) for q in V])
 with ProcessPoolExecutor(max_workers=4) as p:res=list(p.map(stress,V))
 for i,name in enumerate(['graphs','nodes','frontier','stress']):
  write(name+'.csv',[r for group in res for r in group[i]])
