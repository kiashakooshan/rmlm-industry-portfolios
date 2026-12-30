"""Small theoretical checks, independent of all benchmark inputs and of the proposed learner."""
import itertools,math,csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import binom
from scipy.integrate import quad
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun');out.mkdir(exist_ok=True)
def write(name,rows):
 with open(out/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ks_tail(n,h):
 if h>n:return 0.
 return math.comb(2*n,n-h)/math.comb(2*n,n)
def cutoff(n,d):
 c=next(k for k in range(n+2) if binom.sf(k-1,n,.25)<=.05/d)
 h=next(k for k in range(1,n+2) if ks_tail(n,k)<=.05/(d*(d-1)))
 return c,h
def gap(R,K):
 # Integer n * max_x(F_K(x)-F_R(x)). Ties sorted R before K.
 n=R.shape[1];ix=np.argsort(np.concatenate([R,K],axis=1),axis=1,kind='stable')
 return np.where(ix<n,-1,1).cumsum(axis=1).max(axis=1)
def ks_check():
 for n in range(1,10):
  M=[]
  for comb in itertools.combinations(range(2*n),n):
   v=np.full(2*n,-1);v[list(comb)]=1;M.append(v.cumsum().max())
  for h in range(1,n+1):assert sum(np.array(M)>=h)==math.comb(2*n,n-h)
 rng=np.random.default_rng(42);A=rng.integers(10,size=(100,25));B=rng.integers(10,size=(100,25))
 assert np.array_equal(gap(A,B),np.max([(B<=x).sum(1)-(A<=x).sum(1) for x in range(10)],axis=0))
 print('PASS: KS reflection formula n=1..9, direct step CDF checks including ties')
def math_check():
 # population probability of M>max(t,bA) with M=max(aU,Z) and t>=1
 b=.8
 for a in (0.,.05,.8):
  for t in (4.,20.):
   val=(1+a)/t-(2*a+b*(1+a))/(2*t*t)+2*a*b/(3*t**3)
   exact=quad(lambda x:((1+a)*x**-2-2*a*x**-3)*(1-b/x),t,np.inf)[0]
   assert abs(val-exact)<1e-12
   print('analytic a,t,unexplained,innovation:',a,t,round(val,8),1/t)
def dag_check():
 count=null=0
 rng=np.random.default_rng(20);n=37;d=6
 for r in range(30):
  C=np.triu((rng.random((d,d))<.43)*rng.uniform(.2,1.3,(d,d)),1)
  B=C+np.eye(d)
  for i in range(d):B=np.maximum(B,B[:,i,None]*B[i,None,:])
  L=B.copy();np.fill_diagonal(L,0)
  T=C>np.max([L[:,i,None]*L[i,None,:] for i in range(d)],axis=0)
  Z=1+rng.pareto(1,(n,d));X=(Z[:,:,None]*B[None,:,:]).max(1)
  for rho in [1.,1.001,1.15]:
   Y=X*np.exp(rng.uniform(-np.log(rho),np.log(rho),size=X.shape))
   for j in range(d):
    other=[i for i in range(d) if i!=j];true=set(np.flatnonzero(T[:,j]))
    Q=Y*np.min(Y[:,j,None]/Y,axis=0);base=Y[:,j]
    records={}
    for mask in range(1<<(d-1)):
     P=[i for h,i in enumerate(other) if (mask>>h)&1]
     Bp=Q[:,P].max(1) if P else np.zeros(n)
     R=np.where(base>rho**4*Bp*(1+1e-12),base/rho,0)
     records[mask]=R;count+=1
     if true.issubset(P):
      null+=1;assert (R<=Z[:,j]*(1+1e-12)).all()
      for k in other:
       assert gap(R[None,:],rho*Y[None,:,k])[0]<=gap(Z[None,:,j],Z[None,:,k])[0]
    for m in records:
     for h in range(d-1):assert (records[m|(1<<h)]<=records[m]).all()
 print('PASS: all subsets, monotonicity and deterministic domination. Total, covered:',count,null)
def trial():
 rows=[];rho=1.001;b=.8;N=2000
 for n in [64,192,1024]:
  c,h=cutoff(n,3)
  rng=np.random.default_rng(np.random.SeedSequence([201228,n]))
  counters={}
  for block in range(N//100):
   A,U,Z=1+rng.pareto(1,(3,100,n))
   h1,h2,h3=np.exp(rng.uniform(-np.log(rho),np.log(rho),size=(3,100,n)))
   for a in [0.,.05,.8]:
    X=np.maximum.reduce([b*A,a*U,Z])
    for name in ['exact','ignored','adjusted']:
     Y,V,W=(X,A,U) if name=='exact' else (X*h3,A*h1,U*h2)
     r=rho if name=='adjusted' else 1.
     f=V*(Y/V).min(1)[:,None]
     R=np.where(Y>r**4*f*(1+1e-12),Y/r,0)
     if a==0 and name!='ignored':assert (R<=Z*(1+1e-12)).all()
     ct=(R>4).sum(1);ks=np.maximum(gap(R,r*V),gap(R,r*W))
     val=counters.setdefault((a,name),np.zeros(2,dtype=int))
     val+=np.array([(ct>=c).sum(),(ks>=h).sum()])
  for (a,name),(v,w) in counters.items():
   rows.append(dict(n=n,a=a,mode=name,reps=N,count_cut=c,ks_cut=h,count_flags=v,ks_flags=w,count_rate=v/N,ks_rate=w/N))
   print(n,a,name,c,h,v/N,w/N)
 write('motif.csv',rows)
if __name__=='__main__':ks_check();math_check();dag_check();trial()
