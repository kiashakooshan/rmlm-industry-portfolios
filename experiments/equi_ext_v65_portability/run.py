import bz2,hashlib,sys,struct
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from score import scores

def danube(path):
    blob=Path(path).read_bytes()
    if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!='ca2e86fa7d8786536b95d0a7324ef04150b3f979':
        raise ValueError('Requires exact archived Danube blob, see README')
    raw=bz2.decompress(blob)
    def matrix(pos,n,d):
        assert struct.unpack_from('>ii',raw,pos)==(526,n*d)
        end=pos+8+n*d*8
        assert struct.pack('>iiii',13,2,n,d) in raw[end:end+80]
        return np.frombuffer(raw,'>f8',n*d,pos+8).reshape((n,d),order='F').astype(float)
    e=matrix(3756,30,2)
    assert np.all(e==e.astype(int)) and e.min()==1 and e.max()==31
    a=np.zeros((31,31),bool)
    a[tuple(e.astype(int).T-1)]=True
    assert (a|a.T).sum()==60 and not a.trace()
    return matrix(11003995,428,31),a|a.T

def simulate(d,r):
    rng=np.random.default_rng([20261214,d,r])
    adj=np.triu(rng.random((d,d))<2/(d-1),1)
    w=rng.uniform(.6,.9,(d,d))*adj
    eps=1/rng.random((1000,d))
    conf=np.zeros_like(eps)
    for _ in range(d//10):
        ids=rng.choice(d,5,replace=False)
        conf[:,ids]=np.maximum(conf[:,ids],rng.uniform(.5,.8,5)/rng.random((1000,1)))
    perm=rng.permutation(d)
    for label,base in [('clean',eps),('latent',np.maximum(eps,conf))]:
        x=base.copy()
        for j in range(d):
            for i in np.flatnonzero(adj[:,j]):
                x[:,j]=np.maximum(x[:,j],w[i,j]*x[:,i])
        yield label,x[:,perm],adj[perm][:,perm]

def evaluate(label,r,X,A):
    n,d=X.shape
    rng=np.random.default_rng([1701,d,r])
    ix=rng.permutation(d)
    s=scores(X)
    shuffle=scores(X[rng.permutation(n)][:,ix])
    real=label=='Danube'
    mask=np.triu(np.ones_like(A),1) if real else ~np.eye(d,dtype=bool)
    out=dict(dataset=label,d=d,n=n,rep=r,edges=A[mask].sum(),prevalence=A[mask].mean())
    for name,m in s.items():
        err=np.abs(shuffle[name]-m[ix][:,ix]).max()
        assert err<1e-12
        out[name+'_err']=err
        if real: m=np.maximum(m,m.T)
        out[name]=average_precision_score(A[mask],m[mask])
    return out

if __name__=='__main__':
    data=[evaluate(label,r,x,a) for d in (10,30,60) for r in range(4) for label,x,a in simulate(d,r)]
    if len(sys.argv)>1: data.append(evaluate('Danube',0,*danube(sys.argv[1])))
    df=pd.DataFrame(data)
    df.to_csv('per_graph.csv',index=False)
    print(df.groupby(['dataset','d']).mean().round(5).to_string())
    print(df.filter(like='_err').max())
