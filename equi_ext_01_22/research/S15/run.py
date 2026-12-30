"""Exploratory synthetic one-step probes. Run from this directory. No benchmark inputs."""
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[t]='1'
from pathlib import Path
import numpy as np, joblib,networkx as nx,hashlib, csv,itertools,sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
from src.original import features,prep,solve,exact_mask
from collections import defaultdict
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun');out.mkdir(exist_ok=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
m=Path('src/models.joblib')
assert sha(m.read_bytes())=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
model=joblib.load(m)['context_HGB'][1]
historical=[r['member'] for r in csv.DictReader(open('src/fit_inputs.csv')) if r['member'].startswith('train/') and r['member'].endswith('/X.csv')]
assert len(historical)==108 and set(int(k.split('_')[-3]) for k in historical)=={20,50,100}
def write(name,items):
 with open(out/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def sim(d,n,m,rng):
 i,j=np.triu_indices(d,1);u=rng.choice(len(i),m*d,replace=False)
 C=np.zeros((d,d));C[i[u],j[u]]=rng.uniform(.35,.85,len(u))
 X=1+rng.pareto(1,(n,d));B=np.eye(d)
 for j in range(1,d):
  X[:,j]=np.maximum(X[:,j],(X[:,:j]*C[:j,j]).max(1))
  B[:,j]=np.maximum(B[:,j],(B[:,:j]*C[:j,j]).max(1))
 # strongest alternative must start with an intermediate vertex
 Z=B.copy();np.fill_diagonal(Z,0)
 alt=np.zeros_like(Z)
 for r in range(d):alt=np.maximum(alt,C[:,r,None]*Z[r,None,:])
 T=C>alt
 assert (T<=(C>0)).all()
 # independent check of max-times closure of essential graph
 D=C*T+np.eye(d)
 for r in range(d):D=np.maximum(D,D[:,r,None]*D[r,None,:])
 assert np.allclose(B,D)
 idx=rng.permutation(d)
 return X[:,idx],T[np.ix_(idx,idx)]
def reach(a):
 r=a.copy()
 for i in range(len(r)):r|=r[:,i,None]&r[i,None,:]
 assert not r.diagonal().any()
 return r
def evidence(y,b,P,i,ps):
 f=np.maximum(b,P[ps].max(0)) if len(ps) else b
 h=P[i]
 err=np.abs(y-f);new=np.abs(y-np.maximum(f,h))
 delta=err-new;win=delta.clip(0);hurt=(-delta).clip(0)
 S=win.sum();k=len(y);c=np.abs(y-b).sum()+1e-12
 g=k/2*np.log((err.mean()+1e-12)/(new.mean()+1e-12))
 return g,[S/c,hurt.sum()/c,S*S/(win@win+1e-20)/k,win.max()/(S+1e-12),np.mean(h>f+1e-12),np.mean((h>b+1e-12)&(h<=f+1e-12))]
def infer(X,key):
 n,d=X.shape
 F=features(X)[1];assert F.shape==(d,d,44)
 S=model.predict_proba(F.reshape(-1,44))[:,1].reshape(d,d);np.fill_diagonal(S,0.)
 mask=exact_mask(S,X,5*d)
 assert mask.sum()==10*d
 z,b,P=prep(X); k=len(z);pen=.5*(np.log(k)+2*np.log(d))
 A,tie,_=solve(z,b,P,mask,1)
 B,btie,_=solve(z,b,P,mask,.5)
 possible=mask&~A&~reach(A).T&(A.sum(0)<10)[None,:]
 low,high=0,0
 rows=[];edges=[];codes=[]
 hashes=[hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).digest() for x in X.T]
 if not tie:
  for i,j in zip(*np.where(possible)):
   ps=np.flatnonzero(A[:,j])
   g,actual=evidence(z[:,j],b[j],P[j],i,ps)
   assert g<=pen+1.01e-9
   if g<=1e-9:continue
   code=hashlib.sha256(hashes[i]+hashes[j]).digest()
   alt=[l for l in range(d) if l!=i and l!=j and not A[l,j]]
   fake=sorted(alt,key=lambda l:hashlib.sha256(code+hashes[l]).digest())[:len(ps)]
   assert len(fake)==len(ps)
   _,placebo=evidence(z[:,j],b[j],P[j],i,fake)
   _,empty=evidence(z[:,j],b[j],P[j],i,[])
   rows.append([*F[i,j],S[i,j],S[j,i],g/pen,*actual,*placebo,*empty])
   edges.append((i,j));codes.append(code)
 return dict(A=A,half=B,tie=tie,btie=btie,edges=edges,codes=codes,F=np.array(rows).reshape(-1,65))
def propose(state,score,threshold):
 A=state['A'].copy();jseen=set();r=reach(A)
 for ix in sorted(range(len(score)),key=lambda l:(-score[l],state['codes'][l])):
  if score[ix]<threshold:break
  i,j=state['edges'][ix]
  if j in jseen:continue
  jseen.add(j)
  if r[j,i] or A[:,j].sum()>=10:continue
  A[i,j]=True
  # all ancestors of i now reach j and its descendants
  left=r[:,i].copy();left[i]=True;right=r[j].copy();right[j]=True
  r|=left[:,None]&right[None,:]
 assert np.array_equal(reach(A),r) and A.sum(0).max()<=10
 return A
def ranking(g,p):
 by=defaultdict(list)
 for l,(i,j) in enumerate(g['edges']):by[j].append(l)
 hits=[];aucs=[]
 for ix in by.values():
  truth=g['y'][ix];s=p[ix]
  if truth.all() or not truth.any():continue
  ids=sorted(ix,key=lambda l:(-p[l],g['codes'][l]))
  hits.append(g['y'][ids[0]])
  diff=s[truth,None]-s[None,~truth]
  aucs.append(((diff>0)+.5*(diff==0)).mean())
 return [len(hits),np.mean(hits) if hits else None,np.mean(aucs) if aucs else None]
def metrics(T,A):
 a=A.sum();t=T.sum();tp=(T&A).sum()
 return dict(f1=2*tp/(a+t),precision=tp/max(a,1),recall=tp/t,pred=a,tp=tp)
arms=dict(raw44=list(range(44)),strong=list(range(47)),context=list(range(53)),placebo=list(range(47))+list(range(53,59)),empty=list(range(47))+list(range(59,65)))
probes={};led=[];test=[];results=[]
for split in [0,1]:
 group=[]
 for d,n,m,rep in itertools.product(([32,48] if split==0 else [32,64]),[64,192],[2,4],range(12 if split==0 else 10)):
  key=[150627,split,d,n,m,rep];name='_'.join(map(str,key))
  X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
  a=infer(X,key);a['y']=np.array([T[i,j] for i,j in a['edges']],bool)
  rec=dict(id=name,split=split,d=d,n=n,m=m,rep=rep,xhash=sha(X.tobytes()),thash=sha(T.tobytes()),tie=int(a['tie']),half_tie=int(a['btie']),candidates=len(a['y']),positives=a['y'].sum())
  led.append(rec);group.append(a)
  if split:
   scores=dict(gain=a['F'][:,46],frozen=a['F'][:,44])
   for arm,cols in arms.items():
    sc,lr=probes[arm];scores[arm]=lr.predict_proba(sc.transform(a['F'][:,cols]))[:,1] if len(a['y']) else np.empty(0)
   for arm in ['base','half',*scores]:
    if arm in scores:
     pred=propose(a,scores[arm],.5);z=ranking(a,scores[arm])
    else:pred=a['A' if arm=='base' else 'half'];z=['','','']
    results.append(dict(id=name,d=d,n=n,m=m,rep=rep,arm=arm,mixed=z[0],top=z[1],auc=z[2],**metrics(T,pred),added=(pred&~a['A']).sum(),added_true=(pred&T&~a['A']).sum()))
 if split==0:
  x=np.vstack([g['F'] for g in group]);y=np.concatenate([g['y'] for g in group]);weights=np.concatenate([np.full(len(g['y']),1/len(g['y'])) for g in group if len(g['y'])]);weights/=weights.mean()
  assert len(weights)==len(x)==len(y)
  for arm,cols in arms.items():
   sc=StandardScaler().fit(x[:,cols],sample_weight=weights);lr=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(sc.transform(x[:,cols]),y,sample_weight=weights)
   assert lr.n_iter_[0]<2000
   probes[arm]=(sc,lr)
  print('diagnostic train',len(group),len(y),y.sum(),flush=True)
assert len({r['xhash'] for r in led})==len({r['thash'] for r in led})==len(led)==176
write('ledger.csv',led);write('per_graph.csv',results)
print('complete',len(results))
