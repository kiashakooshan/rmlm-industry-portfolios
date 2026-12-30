from core import *
import pickle
from scipy.stats import binom
from concurrent.futures import ProcessPoolExecutor
def check_raw(X,j,idx,t=4.):
 y=X[:,j];n,d=X.shape
 f=(X[:,idx]*np.min(y[:,None]/X[:,idx],axis=0)).max(1) if len(idx) else np.zeros(n)
 count=int(((y>t)&(y>f*(1+1e-12))).sum())
 p=float(binom.sf(count-1,n,1/t))
 return count,p,int(p<=.05/d)
def one(row):
 key=list(map(int,row['id'].split('_')));ns,s,d,n,m,rep=key
 assert (ns,s) in [(150627,0),(190628,1)]
 X,T=sim(d,n,m,np.random.default_rng(np.random.SeedSequence(key)))
 assert sha(X.tobytes())==row['xhash'] and sha(T.tobytes())==row['thash']
 U=features(X)[1];H=model.predict_proba(U.reshape(-1,44))[:,1].reshape(d,d);np.fill_diagonal(H,0)
 M,K,V=[exact_mask(H,X,h*d) for h in [4,5,7]]
 assert (M<=K).all() and (K<=V).all()
 z,b,P=prep(X);A,tie,_=solve(z,b,P,M,1);reachA=reach(A)
 R=V&~M;ind=list(zip(*np.where(R)));assert len(ind)==6*d
 deg=M.sum(0);pa=A.sum(0);stage=[];initial=[];child=[];extra=[];categories=[]
 for j in range(d):
  ps=np.flatnonzero(A[:,j]);v=np.flatnonzero(M[:,j])
  y=z[:,j];f=np.maximum(b[j],P[j,ps].max(0)) if len(ps) else b[j]
  rem=(y-f).clip(0)
  inc=H[M[:,j]&~A[:,j],j]
  initial.append([np.log(n),np.log(d),pa[j],deg[j],inc.max(initial=0),R[:,j].sum()])
  child.append([rem.mean(),rem.max()])
  left=T[:,j]&~A[:,j]
  kind='complete' if not left.any() else ('outside' if not (left&M[:,j]).any() else 'internal_or_mixed')
  checks=[check_raw(X,j,ps),check_raw(X,j,v)]
  categories.append(dict(j=j,kind=kind,true_frontier=int((R[:,j]&T[:,j]).sum()),missing=int(left.sum()),outside=int((T[:,j]&~M[:,j]).sum()),**{a+'_'+k:val for a,ck in zip(['parent','mask'],checks) for k,val in zip(['count','p','flag'],ck)}))
 for i,j in ind:
  y=z[:,j];ps=np.flatnonzero(A[:,j]);p=P[j,i];f=np.maximum(b[j],P[j,ps].max(0)) if len(ps) else b[j]
  high=z[:,i]>np.quantile(z[:,i],.90)
  def stats(env):
   delta=np.abs(y-env)-np.abs(y-np.maximum(env,p));c=np.abs(y-b[j]).sum()+1e-12
   return [delta.sum()/c,(-delta).clip(0).sum()/c,(p>env+1e-12).mean(),((y-env).clip(0)*high).sum()/c]
  raw=stats(b[j]);cur=stats(f)
  stage.append([*U[i,j],H[i,j],H[j,i],pa[i],pa[j],deg[i],deg[j],int(reachA[i,j]),int(reachA[j,i]),*raw,*cur,*child[j]])
  extra.append([H[i,j],H[j,i],*raw,*cur])
 feats=np.array(stage);extra=np.array(extra);nodes=[]
 assert feats.shape==(6*d,62)
 for j in range(d):
  part=extra[[k for k,(_,v) in enumerate(ind) if v==j]]
  def pool(lo,hi):
   a=part[:,lo:hi]
   return np.r_[a.max(0),a.mean(0)] if len(a) else np.zeros(2*(hi-lo))
  nodes.append(np.r_[initial[j],pool(0,6),pool(6,10),child[j]])
 meta=dict(id=row['id'],d=d,n=n,m=m,rep=rep,tie4=int(tie))
 return dict(meta=meta,A=A,M=M,K=K,R=R,H=H,X=X,T=T,ind=ind,pairs=feats,child=np.array(nodes),status=categories)
def cache():
 with open(out/'cache','rb') as f:return pickle.load(f)
if __name__=='__main__':
 rows=list(csv.DictReader(open('train.csv')))
 assert len(rows)==len({r['xhash'] for r in rows})==96
 with ProcessPoolExecutor(max_workers=4) as p:L=list(p.map(one,rows))
 with open(out/'cache','wb') as f:pickle.dump(L,f)
 print(len(L))
