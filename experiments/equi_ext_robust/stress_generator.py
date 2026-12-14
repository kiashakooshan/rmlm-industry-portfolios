"""V6.7 stress generator, new seed namespace; adds short and concave-additive scenarios."""
import numpy as np
SCENARIOS=['matched', 'frechet_scale', 'weak', 'dense', 'hidden_additive', 'mixed_hard']
def make(role,s,r,m,d=None):
    d=d or (100 if s==5 else 60); n=300 if s in (5,6) else 600
    st,wr,nr,hr,pr=[np.random.default_rng([68192026,role,s,r,m,i]) for i in range(5)]
    density=(5 if s in (3,5) else 2)/(d-1)
    p=density if s!=5 else np.minimum(density*np.where(np.arange(d)[:,None]%10==0,3.,.8),.9)
    a=np.triu(st.random((d,d))<p,1); lo,hi=(.08,.45) if s in (2,5) else (.6,.9); w=a*wr.uniform(lo,hi,(d,d))
    if s in (1,5):
        alpha=2 if s==1 else nr.uniform(1.4,3.5,d)
        x=(-np.log(nr.uniform(1e-12,1,(n,d))))**(-1/alpha)*np.exp(nr.uniform(-1.5,1.5,d))
    else:x=nr.pareto(2,(n,d))+1
    if s in (4,5) or (s==0 and r%2):
        for _ in range(max(1,d//10)):
            ids=hr.choice(d,5,replace=False); h=(hr.pareto(2,(n,1))+1)*hr.uniform(.5,1.8,5)
            if s in (4,5):x[:,ids]+=h
            else:x[:,ids]=np.maximum(x[:,ids],h)
    for j in range(d):
        for i in np.flatnonzero(a[:,j]):
            v=w[i,j]*x[:,i]
            if m==0:x[:,j]=np.maximum(x[:,j],v)
            else:x[:,j]+=v if s!=7 else w[i,j]*np.sqrt(x[:,i])
    truth=a.copy()
    if m==0:
        for src in range(d):
            best=np.zeros(d)
            for v in range(src+1,d):
                indirect=max((best[k]*w[k,v] for k in range(src+1,v) if a[k,v]),default=0.)
                if a[src,v] and w[src,v]<=indirect+1e-12:truth[src,v]=False
                best[v]=max(w[src,v],indirect)
        cl=w.copy()
        for k in range(d):cl=np.maximum(cl,cl[:,k,None]*cl[None,k,:])
        alt=np.max(w[:,:,None]*cl[None,:,:],axis=1); assert np.array_equal(truth,a&(w>alt+1e-12))
    perm=pr.permutation(d); return x[:,perm],truth[perm][:,perm]
