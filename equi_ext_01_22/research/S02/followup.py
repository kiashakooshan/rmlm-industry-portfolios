"""Post hoc extension. Independent panel namespace. See README."""
from study import *
def diverse(x,order):
    # Farthest first, initialized with first random positive, z-scored training space.
    xx=x[order];chosen=[0]
    d=np.full(len(xx),np.inf)
    while len(chosen)<K:
        d=np.minimum(d,((xx-xx[chosen[-1]])**2).sum(1))
        d[chosen]=-1
        chosen.append(int(d.argmax()))
    return order[chosen]
def rules(A,B,C):
    # Ideal clean setting: empirical lower endpoint with at least two near-identical hits.
    # Inspired by minimum-ratio literature. Analytic A->B order known in this toy.
    def atom(x):
        u=x.min(1)
        repeated=(np.isclose(x,u[:,None],rtol=1e-10,atol=0)).sum(1)>=2
        return np.where(repeated,u,0.)
    ab=atom(B/A);ac=atom(C/A);bc=atom(C/B)
    return np.column_stack([ac>ab*bc+1e-10,bc>0]).astype(float)
def with_raw(rng,g,n,d,m):
    z=rng.permutation(np.tile(W,(g//4,1)))
    A,B0,C0=rng.pareto(1,(3,g,n))+1
    B=np.maximum(B0,.8*A)
    C=np.maximum(C0,np.maximum(d*z[:,0,None]*A,m*z[:,1,None]*B))
    return z,A,B,C
def check_invariants():
    p=np.array([[.2,.75],[.7,.8],[.15,.26]])
    y=np.array([1,0,1])
    q=posterior(p,y)
    logit=np.log(p/(1-p))
    def loss(v):
        prob=1/(1+np.exp(-v));p0=np.prod(1-prob,axis=1)
        return -np.log(np.where(y==0,p0,1-p0)).sum()
    for i in range(3):
        for j in range(2):
            h=np.zeros_like(p); h[i,j]=1e-5
            assert abs((loss(logit+h)-loss(logit-h))/2e-5-(p-q)[i,j])<1e-7
    assert np.array_equal(W.max(1),W[:,::-1].max(1))
    assert sum((W[:,::-1]==W).all(1))==2
    # A perfect OR explanation and a duplicated-reachability shortcut
    # give exactly the same task labels, but disagree on the two single-path types.
    assert np.array_equal(np.repeat(W.max(1)[:,None],2,axis=1).max(1),W.max(1))
def run():
    check_invariants()
    rows=[]; queries=[]
    for rep in range(REPS):
        ss=np.random.SeedSequence([3579,rep]).spawn(6)
        rng=[np.random.default_rng(k) for k in ss]
        X,z,_=panel(rng[0],256,40,.75,.8); mu=X.mean(0);sd=X.std(0);x=(X-mu)/sd
        tests={}
        for j,(scope,dc,mc) in enumerate([('same',.75,.8),('weaker',.60,.65)],1):
            tx,tz,tr=panel(np.random.default_rng(ss[j]),512,40,dc,mc)
            yz,A,B,C=with_raw(rng[j],512,40,dc,mc)
            assert np.array_equal(yz,tz)
            assert np.array_equal(tr,np.stack([(C/A).min(1),(C/B).min(1)],1))
            tests[scope]=((tx-mu)/sd,tz)
            for noise in [0.,.01]:
                a,b,c=[a*np.exp(noise*rng[5].normal(size=a.shape)) for a in [A,B,C]]
                sx=np.column_stack([np.log((c/a).min(1)),np.log((c/b).min(1)),
                         *[corr(v,u) for v,u in [(a,c),(b,c),(a,b)]]])
                if not noise:assert np.allclose(sx,tx)
                dest=scope+('_jitter' if noise else '')
                tests[dest]=((sx-mu)/sd,tz)
                rows.append(dict(rep=rep,scope=dest,method='atom_rule',**metrics(tz,rules(a,b,c))))
                pr=np.stack([(c/a).min(1),(c/b).min(1)],1)+1e-12>=[.75,.80]
                rows.append(dict(rep=rep,scope=dest,method='fixed_rule',**metrics(tz,pr.astype(float))))
        base=rng[3].permutation(np.flatnonzero(z.max(1))); w0=init(rng[4])
        for mode in ['soft','random8','uncertain8','disagree8','diverse8','one_pass8','negative8','full']:
            order=diverse(x,base) if mode=='diverse8' else base
            if mode in ('one_pass8','negative8'):
                w,ids=modified(x,z,w0,order,mode)
            else:
                w,ids,_=train(x,z,None,w0,'random8' if mode=='diverse8' else mode,order)
            if len(ids):
                assert len(np.unique(ids))==K and np.all(z[ids].max(1))
                counts=[int((z[ids]==pair).all(1).sum()) for pair in W[1:]]
                queries.append(dict(rep=rep,method=mode,mediated_only=counts[0],direct_only=counts[1],both=counts[2]))
            for scope,(tx,tz) in tests.items():
                p=predict(tx,w)[1]
                rows.append(dict(rep=rep,scope=scope,method=mode,**metrics(tz,p)))
    write('followup.csv',rows);write('followup_queries.csv',queries)
    for mode in dict.fromkeys(a['method'] for a in rows):
        print(mode,end=' ')
        for scope in tests:
            a=np.array([q['exact_both'] for q in rows if q['method']==mode and q['scope']==scope])
            print(scope,round(a.mean()*100,2),end=' ')
        print()
    for mode in ['random8','uncertain8','disagree8','diverse8']:
        print(mode, [round(np.mean([r[c] for r in queries if r['method']==mode]),2) for c in ['direct_only','mediated_only','both']])
def corr(X,Y):
    x=np.log(X);x-=x.mean(1,keepdims=True)
    y=np.log(Y);y-=y.mean(1,keepdims=True)
    return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
def modified(x,z,w0,order,mode):
    # Same 60-step warm-up. Then either freeze q or retain only
    # logically certain negatives and the 8 supervised positives.
    w=[a.copy() for a in w0]; v=[np.zeros_like(a) for a in w];s=[a.copy() for a in v]
    y=z.max(1);ids=order[:K]
    for step in range(1,STEPS+1):
        h,p=predict(x,w)
        if step<=WARM+1:q=posterior(p,y)
        grad=(p-q)/len(z)
        if step>WARM:
            if mode=='negative8':grad[y==1]=0
            grad[ids]=(p[ids]-z[ids])/len(ids)
        dh=(grad@w[2].T)*(1-h*h)
        for i,g in enumerate([x.T@dh,dh.sum(0),h.T@grad,grad.sum(0)]):
            v[i]=.9*v[i]+.1*g;s[i]=.999*s[i]+.001*g*g
            w[i]-=.025*(v[i]/(1-.9**step))/(np.sqrt(s[i]/(1-.999**step))+1e-8)
    return w,ids
if __name__=='__main__':run()
