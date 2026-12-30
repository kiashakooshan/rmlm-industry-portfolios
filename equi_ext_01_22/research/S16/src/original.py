import numpy as np, networkx as nx, hashlib
from scipy.stats import rankdata
def features(x):
 n,d=x.shape;r=rankdata(x,axis=0);u=r/(n+1);z=np.log(n/(n+1-r));cols=[];gs=[]
 for q in [.7,.85,.95]:
  t=(u>q).astype(float);den=t.sum(0);g=(t.T@u+2)/(den[:,None]+4);o=t.T@t/np.maximum(np.sqrt(den[:,None]*den[None,:]),1);cols += [g,g.T,g-g.T,o];gs.append(g)
 def corr(v):
  v=v-v.mean(0);v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12);return v.T@v
 def partial(c,lam):
  inv=np.linalg.inv(c+lam*np.eye(d));return -inv/np.sqrt(np.diag(inv)[:,None]*np.diag(inv)[None,:])
 r=corr(u);l=corr(z);p=partial(r,.1);p2=partial(l,.1);cols += [r,l,p,p2,partial(l,.5)]
 # Tail max-plus singleton improvement under shared empirical common shock proxy.
 q=1-n**(-.3);v=np.exp(z);ix=(v>np.quantile(v,q,axis=0)).any(1);zz=z[ix];s=(v[ix]>1/(1-q)).sum(1).astype(float);s=(s-s.mean())/max(s.std(ddof=1),1e-12);k=len(zz)
 gain=np.empty((d,d));disp=np.empty((d,d))
 for j in range(d):
  base=np.maximum(np.quantile(zz[:,j],.05),s+np.quantile(zz[:,j]-s,.05));pred=zz+np.quantile(zz[:,j,None]-zz,.05,axis=0);err=np.abs(zz[:,j]-base).mean();gain[:,j]=np.log((err+1e-12)/(np.abs(zz[:,j,None]-np.maximum(base[:,None],pred)).mean(0)+1e-12));disp[:,j]=np.quantile(z[:,j,None]-z,.5,axis=0)-np.quantile(z[:,j,None]-z,.05,axis=0)
 cols += [gain,gain.T,gain-gain.T,disp,disp.T,disp-disp.T,np.full((d,d),np.log(n)),np.full((d,d),np.log(d)),np.full((d,d),np.log(k))]
 pair=np.stack(cols,axis=-1);ctx=[]
 for a in [np.maximum(2*gs[0]-1,0),np.maximum(2*gs[1]-1,0),gain.clip(0)/(1+gain.clip(0))]:
  a=a.copy();np.fill_diagonal(a,0);mx=np.zeros_like(a);common=np.zeros_like(a)
  for k in range(d):
   mx=np.maximum(mx,a[:,k,None]*a[None,k,:]);common=np.maximum(common,a[k,:,None]*a[k,None,:])
  ctx += [mx,mx.T,a-mx,common,np.broadcast_to(a.sum(0)[None,:]/d,(d,d)),np.broadcast_to(a.sum(1)[:,None]/d,(d,d))]
 return pair,np.concatenate([pair,np.stack(ctx,axis=-1)],axis=-1),gs[1],np.maximum(abs(p),abs(p2)),gain


def exact_mask(s,x,B):
    d=x.shape[1]; i,j=np.triu_indices(d,1); v=np.maximum(s,s.T)[i,j]
    if not np.isfinite(v).all() or not 0<B<=len(v): raise ValueError('invalid score or budget')
    h=[hashlib.sha256(np.asarray(x[:,c],dtype='<f8').tobytes()).digest() for c in range(d)]
    if len(set(h))!=d: raise ValueError('identical column hashes')
    keys=[hashlib.sha256(b'EQUI73'+b'\x00'+b''.join(sorted((h[a],h[b])))).digest() for a,b in zip(i,j)]
    if len(set(keys))!=len(keys): raise ValueError('priority collision')
    cut=np.partition(v,-B)[-B]; hi=np.flatnonzero(v>cut+1e-12); mid=np.flatnonzero((v>=cut-1e-12)&(v<=cut+1e-12))
    sel=np.r_[hi,sorted(mid,key=lambda k:keys[k])[:B-len(hi)]].astype(int)
    assert len(sel)==B and len(np.unique(sel))==B
    m=np.zeros((d,d),bool);m[i[sel],j[sel]]=True;return m|m.T


def prep(x):
 n,d=x.shape;v=n/(n+1-rankdata(x,axis=0));q=1-n**(-.3);mask=(v>np.quantile(v,q,axis=0)).any(1);z=np.log(v[mask]);s=(v[mask]>1/(1-q)).sum(1).astype(float);s=(s-s.mean())/max(s.std(ddof=1),1e-12);k=len(z);base=np.empty((d,k));pred=np.empty((d,d,k))
 for j in range(d):
  base[j]=np.maximum(np.quantile(z[:,j],.05),s+np.quantile(z[:,j]-s,.05));pred[j]=(z+np.quantile(z[:,j,None]-z,.05,axis=0)).T
 return z,base,pred

def prior(s):
 m=~np.eye(len(s),dtype=bool);a=np.zeros_like(s);a[m]=2*(rankdata(s[m])-.5)/m.sum()-1;return a

def solve(z,base,pred,mask,gamma,prior_score=None,alpha=0):
 """Cached max-plus add/delete/reverse search. Stop on ambiguous best moves."""
 k,d=z.shape;pen=.5*(np.log(k)+2*gamma*np.log(d));cost=np.zeros((d,d)) if prior_score is None else alpha*pen*prior_score
 a=np.zeros((d,d),bool);parents=[set() for _ in range(d)];cur=np.zeros(d);add=np.full((d,d),np.inf);delete=np.full((d,d),np.inf)
 def env(j,ps):return np.maximum(base[j],pred[j,list(ps)].max(0)) if ps else base[j]
 def score(j,ps):return .5*k*np.log(np.mean(np.abs(z[:,j]-env(j,ps)))+1e-12)+pen*len(ps)-cost[list(ps),j].sum()
 def refresh(j):
  ps=parents[j];cur[j]=score(j,ps);add[:,j]=np.inf;delete[:,j]=np.inf
  if len(ps)<10:
   ids=np.flatnonzero(mask[:,j]&~a[:,j]);fit=np.maximum(env(j,ps),pred[j,ids]);add[ids,j]=.5*k*np.log(np.mean(np.abs(z[:,j]-fit),axis=1)+1e-12)+pen*(len(ps)+1)-cost[list(ps),j].sum()-cost[ids,j]-cur[j]
  for i in ps:delete[i,j]=score(j,ps-{i})-cur[j]
 for j in range(d):refresh(j)
 history=[cur.sum()];tie=False
 for step in range(1000):
  # Reachability using DAG dynamic programming in reverse topological order.
  G=nx.from_numpy_array(a,create_using=nx.DiGraph);reach=a.copy()
  for j in reversed(list(nx.topological_sort(G))):
   ids=np.flatnonzero(a[j]);
   if len(ids):reach[j]|=np.any(reach[ids],axis=0)
  adds=np.where(reach.T,np.inf,add);rev=np.full_like(add,np.inf)
  ii,jj=np.where(a);possible=np.isfinite(add[jj,ii]);ii=ii[possible];jj=jj[possible]
  if len(ii):
   # remove direct edge from the alternative-path test
   alt=a[ii].copy();alt[np.arange(len(ii)),jj]=False;valid=~np.any(alt&reach[:,jj].T,axis=1);i=ii[valid];j=jj[valid];rev[i,j]=delete[i,j]+add[j,i]
  vals=np.stack([adds,delete,rev]);best=vals.min()
  if best>=-1e-9:break
  ids=np.argwhere(np.abs(vals-best)<=1e-9)
  if len(ids)>1:tie=True;break
  op,i,j=ids[0]
  if op==0:a[i,j]=1;parents[j].add(i)
  else:a[i,j]=0;parents[j].remove(i)
  if op==2:a[j,i]=1;parents[i].add(j);refresh(i)
  refresh(j);history.append(cur.sum());assert history[-1]<history[-2]-1e-9
 else:raise RuntimeError('step cap')
 assert nx.is_directed_acyclic_graph(G) and np.all(a<=mask) and not a.diagonal().any()
 return a,tie,history[-1]


