from generate import *
import warnings,json
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('error',ConvergenceWarning)
def fit(L):
 X=np.vstack([q['F'] for q in L]);y=np.concatenate([q['y'] for q in L])
 w=np.concatenate([np.full(len(q['y']),1/len(q['y'])) for q in L if len(q['y'])]);w/=w.mean()
 sc=StandardScaler().fit(X,sample_weight=w)
 lr=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(sc.transform(X),y,sample_weight=w)
 def pred(x):
  if not len(x):return np.empty(0)
  return lr.predict_proba(sc.transform(np.asarray(x)))[:,1]
 return pred
def modified(q,e,a):
 z,b,P=q['pre'];k,d=z.shape;i,j=q['edges'][e];y=z[:,j]
 f=b[j]
 for h in np.flatnonzero(q['A'][:,j]):f=np.maximum(f,P[j][h])
 if a is not None:
  h,v=q['edges'][a];assert v==j and i!=h;f=np.maximum(f,P[j][h])
 err=np.abs(y-f);new=np.abs(y-np.maximum(f,P[j][i]))
 x=q['F'][e].copy()
 x[46]=k*np.log((err.mean()+1e-12)/(new.mean()+1e-12))/(np.log(k)+2*np.log(d))
 x[47]=np.maximum(new-err,0).sum()/(np.abs(y-b[j]).sum()+1e-12)
 return x
def first(q,pred):
 s=pred(q['F']);A=propose(q,s,.5);r=reach(A)
 idx={j:e for e,(i,j) in enumerate(q['edges']) if A[i,j]}
 assert len(idx)==(A&~q['A']).sum()
 pool=[];p=[];ix=[];codes=[];rows=[]
 for e,(i,j) in enumerate(q['edges']):
  if j not in idx or A[i,j] or A[:,j].sum()>=10 or r[j,i]:continue
  assert np.allclose(modified(q,e,None),q['F'][e],atol=1e-12,rtol=0)
  pool.append((i,j));ix.append(e);p.append(s[idx[j]]);codes.append(q['codes'][e]);rows.append(modified(q,e,idx[j]))
 active=sorted(set(j for i,j in pool),key=lambda j:q['codes'][idx[j]])
 shuffle=sorted(active,key=lambda j:hashlib.sha256(b'shuffle'+q['codes'][idx[j]]).digest())
 perm=dict(zip(active,shuffle))
 return dict(A=A,edges=pool,codes=codes,ix=ix,idx=idx,active=active,s=s,p=np.array(p),s0=s[ix],s1=pred(rows),updated=rows,random=np.array([s[idx[perm[j]]] for i,j in pool]))
def blend(a,w):return (1-w)*a['s0']+w*a['s1']
def methods(a,ct):
 return {name:blend(a,w) for name,w in [('static',0),('hard',1),('half',.5),('adaptive',a['p']),('constant',ct['weight']),('mean',ct['mean']),('shuffle',a['random'])]}
def path(a,s):
 # Greedy decisions for every nested score cut in one pass. Each destination gets only its best attempt.
 r=reach(a['A']);seq=[];seen=set()
 for h in sorted(range(len(s)),key=lambda i:(-s[i],a['codes'][i])):
  i,j=a['edges'][h]
  if j in seen:continue
  seen.add(j)
  if r[j,i] or a['A'][:,j].sum()>=10:continue
  seq.append(h)
  u=r[:,i].copy();u[i]=True;v=r[j].copy();v[j]=True;r|=u[:,None]&v[None,:]
 return np.array(seq,dtype=int)
def apply(a,seq,k):
 B=a['A'].copy()
 for h in seq[:k]:B[a['edges'][h]]=True
 return B
def choose():
 L=cache(0);oof=[None]*len(L)
 for fold in range(4):
  pred=fit([q for q in L if q['meta']['rep']%4!=fold])
  for i,q in enumerate(L):
   if q['meta']['rep']%4==fold:oof[i]=first(q,pred)
 vals=[]
 for w in np.arange(11)/10:
  vals.append((np.mean([metrics(q['T'],apply(a,path(a,blend(a,w)),q['meta']['d']//8))['f1'] for q,a in zip(L,oof)]),w))
 write('train_blend.csv',[dict(weight=w,f1=f) for f,w in vals])
 cfg=dict(weight=max(vals)[1],mean=np.mean([a['s'][a['idx'][j]] for a in oof for j in a['active']]),cuts={})
 arr=defaultdict(list);cuts=[i/50 for i in range(51)]+[2.]
 for q,a in zip(L,oof):
  for name,s in methods(a,cfg).items():
   seq=path(a,s);v=[metrics(q['T'],apply(a,seq,k))['f1'] for k in range(len(seq)+1)]
   arr[name+str(q['meta']['n'])].append([v[sum(s[seq]>=x)] for x in cuts])
 rows=[]
 for name,m in arr.items():
  values=np.mean(m,axis=0);cfg['cuts'][name]=max(zip(values,cuts))[1]
  rows.extend([dict(method_n=name,cut=c,f1=v) for c,v in zip(cuts,values)])
 write('train_cuts.csv',rows)
 (out/'choices.json').write_text(json.dumps(cfg,indent=2));print(cfg)
if __name__=='__main__':choose()
