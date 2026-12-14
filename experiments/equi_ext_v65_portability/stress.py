"""Fresh development check after seeing controls. Namespace 20261215, not test."""
from run import *
from scipy.stats import rankdata

def conditional(X):
    u=rankdata(X,axis=0)/(len(X)+1)
    result=np.zeros((X.shape[1],)*2)
    for q in [.90,.95]:
        t=(u>q).astype(float)
        if t.sum(0).min()<3: raise ValueError('Insufficient tail support')
        result+=(t.T@u)/t.sum(0)[:,None]/2
    np.fill_diagonal(result,0)
    return result

def check(X,r):
    rng=np.random.default_rng([773,r])
    p=rng.permutation(X.shape[1])
    s=conditional(X)
    assert np.max(abs(s[p][:,p]-conditional(X[rng.permutation(len(X))][:,p])))<1e-12
    return s

if __name__=='__main__':
    for d in (10,30,60):
        for r in range(4):
            for _,x,_ in simulate(d,r): check(x,r)
    if len(sys.argv)>1:check(danube(sys.argv[1])[0],0)
    rows=[]
    for d in [15,50]:
        for r in range(8):
            rng=np.random.default_rng([20261215,d,r])
            a=np.triu(rng.random((d,d))<2/(d-1),1)
            w=a*rng.uniform(.6,.9,(d,d))
            e=rng.pareto(2,(600,d))+1
            perm=rng.permutation(d)
            for family in ['max','additive']:
                x=e.copy()
                for j in range(d):
                    for i in np.flatnonzero(a[:,j]):
                        z=w[i,j]*x[:,i]
                        x[:,j]=np.maximum(x[:,j],z) if family=='max' else x[:,j]+z
                x=x[:,perm]
                s=scores(x)
                s['conditional_only']=check(x,r)
                mask=~np.eye(d,dtype=bool)
                y=a[perm][:,perm][mask]
                rows.append(dict(d=d,rep=r,family=family,edges=y.sum(),**{k:average_precision_score(y,m[mask]) for k,m in s.items()}))
    df=pd.DataFrame(rows)
    df.to_csv('stress.csv',index=False)
    print(df.groupby(['family','d']).mean().round(4).to_string())
