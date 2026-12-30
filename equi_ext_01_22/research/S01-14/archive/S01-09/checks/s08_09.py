"""Reconstructed at handoff. Pure Python 3.10+. No input data or model fitting.
Check selected algebra, not all claims from sessions 8 and 9.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb
if not __debug__: raise RuntimeError("Run without -O")
def pairs(u,n=2): return list(map(frozenset,combinations(sorted(u),n)))

def session8():
    # Conditional on a uniform first pair. The four single replacements
    # are equally likely. A random candidate from the observed group is tried.
    P=pairs(range(4))
    for p,a in [(57,32),(64,4),(50,32),(71,4)]:
        p,a=F(p,100),F(a,100)
        joint={(s,t):[1-p-a,a/4,p][len(s&t)]/6 for s,t in product(P,repeat=2)}
        assert sum(joint.values())==1
        fixed=max(sum(w for (s,t),w in joint.items() if s==x or t==y)
                  for x,y in product(P,repeat=2))
        for pi in permutations(range(4)):
            groups=[[s for s in P if min(pi[i] for i in s)==r] for r in range(3)]
            hits=[sum(joint[s,t] for s,t in product(g,repeat=2))/len(g) for g in groups]
            D=sum(hits)
            assert D==p/2+a/8
            # This expression is for two distinct planned targets sharing one item.
            overlap=F(1,3)-a/24
            assert overlap==F(1,3)-D/3+hits[-1]
            assert overlap==fixed  # true in these four examples only
        print('p,a,diagnostic,fixed sharing one item:',p,a,D,overlap)

def rank(rows):
    """Rational elimination over 0/1 event indicators, indexed by latent pair transitions."""
    piv={}
    for a in sorted(set(rows),key=lambda x:(len(x),x)):
        v={i:F(1) for i in a}
        while v:
            k=min(v); mult=v[k]
            if k not in piv:
                piv[k]={i:z/mult for i,z in v.items()}
                break
            for i,z in piv[k].items():
                v[i]=v.get(i,0)-mult*z
                if not v[i]:del v[i]
    return len(piv)

def signal_rank(m):
    # Every possible first-rank class G is available (orders have full support).
    # The second target T must be drawn from G with positive known probability.
    # Conditional probabilities can be rescaled by the randomized design weights.
    U=set(range(m)); P=pairs(U); N=len(P); cells=list(product(P,repeat=2))
    base=set(); extra=set()
    for i in U:
        for n in range(1,m):
            for L in pairs(U-{i},n):
                G=[frozenset((i,j)) for j in L]
                rows=[h for h,(s,w) in enumerate(cells) if s in G]
                base.add(tuple(rows))
                for T in G:
                    base.add(tuple(h for h in rows if cells[h][1]==T))
                    if len(G)==1:
                        for R in pairs(U-T):
                            # T receives low levels; two other paths R receive
                            # medium levels; any remaining path receives high.
                            extra.add(tuple(h for h in rows if cells[h][1] <= T|R))
    r=rank(base); rr=rank(base|extra)
    print('m, columns, binary rank, enriched rank:',m,N*N,r,rr)
    assert r==N*(2*m-2) and rr==N*N

def physical():
    U=set(range(1,6));P=pairs(U)
    lo=F(3,8);mid=F(17,24);hi=F(5,6);eps=F(1,50)
    probe=(hi,F('.71'),F('.61'),F('.525'),F('.525'))
    cost=lambda r:sum(1-x for x in r)
    assert cost(probe)<=2
    for weights in [probe[:4],(hi,mid,lo),(F('.75'),lo)]:
        bounds=[((1-eps)*18*x,(1+eps)*20*x) for x in weights]
        assert all(q>r for (q,p),(l,r) in zip(bounds,bounds[1:]))
    n=0
    for T in P:
        for R in pairs(U-T):
            for usebit in (False,True):
                a={i:lo if i in T else (mid if i in R else hi) if usebit else F(3,4) for i in U}
                assert cost(a.values())==2
                for w in P:
                    for H in product((18,20),repeat=2):
                        M=max(a[i]*v for i,v in zip(w,H))
                        for c in (F(0),F('.45'),F('.5'),F('.54')):
                            for e in [-eps,eps]:
                                z1=(1+e)*M
                                z16=(1+e)*max(F(16)*c,F('.54')*max(a.values())*16,M)
                                assert (T==w)==(z1<10)
                                if T==w:assert (c>F('.45'))==(z16>=8*(1-eps))
                                if usebit:assert (z1>F('14.55'))==(not w.issubset(T|R))
                                n+=1
    print('second-stage corner checks:',n)
    def lab(n):return frozenset((n//10,n%10))
    A={lab(x):lab(y) for x,y in [(12,45),(13,25),(14,35)]}
    B={lab(x):lab(y) for x,y in [(12,35),(13,45),(14,25)]}
    assert set(A.values())==set(B.values())
    n=0
    for perm in permutations(U):
        def first(s):return next(i for i in perm if i in s)
        for s in A:
            for t in P:
                if first(t)!=first(s):continue
                for S2 in [A[s],B[s]]:
                    assert max((lo if i in t else F(3,4))*20 for i in S2)==15
                n+=1
    print('paired histories checked for a common masked output:',n)
    for x in (A,B):
        print('fixed target 12 then 35 or 45:',*[F(sum(s==lab(12) or t==lab(tar)
            for s,t in x.items()),3) for tar in (35,45)])
if __name__=='__main__':
    session8()
    for m in range(4,8):signal_rank(m)
    physical()
