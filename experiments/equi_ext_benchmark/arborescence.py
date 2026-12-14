"""Dense Chu-Liu/Edmonds maximum arborescence, variable root via dummy root.
Independent implementation; validated against NetworkX objective on fixtures.
Scores use source,target orientation. Exact ties resolved by index.
"""
import numpy as np

def fixed_root(w,root):
    n=len(w);p=np.argmax(w,axis=0);p[root]=-1
    # Follow parents until root or previously finished path.
    done={root};cycle=None
    for start in range(n):
        seq=[];seen={};v=start
        while v not in done and v not in seen:
            seen[v]=len(seq);seq.append(v);v=int(p[v])
        if v in seen:
            cycle=seq[seen[v]:];break
        done.update(seq)
    if cycle is None:return p
    c=np.array(cycle);other=np.array([i for i in range(n) if i not in cycle]);m=len(other);idx={int(v):i for i,v in enumerate(other)}
    a=np.full((m+1,m+1),-np.inf);a[:m,:m]=w[np.ix_(other,other)]
    # Each external->cycle edge replaces the selected incoming edge of its target.
    entering=w[np.ix_(other,c)]-w[p[c],c][None,:];enter=np.argmax(entering,axis=1);a[:m,m]=entering[np.arange(m),enter]
    leaving=w[np.ix_(c,other)];leave=np.argmax(leaving,axis=0);a[m,:m]=leaving[leave,np.arange(m)]
    pp=fixed_root(a,idx[root])
    for i,v in enumerate(other):
        if pp[i]==-1:p[v]=-1
        elif pp[i]==m:p[v]=c[leave[i]]
        else:p[v]=other[pp[i]]
    i=pp[m];p[c[enter[i]]]=other[i]
    return p

def variable_root(s):
    d=len(s);s=np.asarray(s,float);off=s[~np.eye(d,dtype=bool)];assert np.isfinite(off).all()
    # Shift real scores to nonnegative; dummy penalty dominates all possible sums.
    w=np.full((d+1,d+1),-np.inf);w[:d,:d]=s-off.min();np.fill_diagonal(w,-np.inf)
    w[d,:d]=-((off.max()-off.min())*d+1.);p=fixed_root(w,d)
    assert (p[:d]==d).sum()==1
    out=np.zeros((d,d),bool)
    for j,i in enumerate(p[:d]):
        if i!=d:out[i,j]=True
    assert out.sum()==d-1
    return out
