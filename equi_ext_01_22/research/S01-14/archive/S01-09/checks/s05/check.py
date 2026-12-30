"""Finite exact checks for mathematical claims in session 5. No fitted models.
Run with Python 3.10+ and assertions enabled. Only standard library modules.
All graph products use scaled integers that are exact on this grid.
"""
from itertools import combinations, product, permutations
from math import factorial, exp
from fractions import Fraction as F
from collections import defaultdict, Counter

if not __debug__:
    raise RuntimeError("Enable assertions")
V = range(4)
edges = list(combinations(V,2))
# grid is 0,1/2,3/4,1. An s->d path has <=3 edges and <=2 attenuations.
D = 4**5
grid = (0,D//2,3*D//4,D)
def mul(a,b):
    v,r = divmod(a*b,D)
    assert not r
    return v
def closure(w,rho):
    B = [[0]*4 for _ in V]
    for i in V: B[i][i] = D
    for i in range(2,-1,-1):
        for j in range(i+1,4):
            B[i][j] = max(mul(mul(w[i,k],rho[i]),B[k][j]) for k in range(i+1,j+1))
    return tuple(tuple(r) for r in B)
ones = (D,)*4
def minimal(b):
    return {(i,j):b[i][j] if b[i][j]>max([0]+[mul(b[i][v],b[v][j]) for v in range(i+1,j)]) else 0 for i,j in edges}
def designs(T):
    for p in product((0,D//4,D//2,3*D//4,D),repeat=len(T)):
        rho=list(ones)
        for t,x in zip(T,p):rho[t]=x
        yield tuple(rho)
def score(b,rho,T):
    return max(mul(mul(b[0][t],b[t][3]),rho[t]) for t in T)
def test_graphs():
    groups=defaultdict(list)
    for weights in product(grid,repeat=len(edges)):
        w=dict(zip(edges,weights))
        groups[closure(w,ones)].append(w)
    stats=Counter()
    for b,worlds in groups.items():
        M=minimal(b)
        assert closure(M,ones)==b
        for T in ((1,),(2,),(1,2)):
            cut = next(designs(T))
            r=closure(M,cut)[0][3]
            low={(i,j):b[i][j] if (i in T or j in T) else M[i,j] for i,j in edges}
            assert closure(low,ones)==b and closure(low,cut)[0][3]==r
            qs = [closure(w,cut)[0][3] for w in worlds]
            for rho in designs(T):
                stats['designs_per_base_summed']+=1
                m=score(b,rho,T)
                width=max(0,m-r)
                # Full matrix observations. Every observed group on the finite grid
                # is a subset of the continuous feasible set, so check upper bounds.
                observed=defaultdict(list)
                for w,q in zip(worlds,qs):
                    Z=closure(w,rho)
                    z=Z[0][3]
                    assert r<=q<=z<=max(q,m)
                    observed[Z].append(q)
                    stats['world_design_checks']+=1
                    # Check all potential strict threshold crossings at grid breakpoints.
                    if r<=m<b[0][3]: assert (q>m)==(z>m)
                assert all(max(v)-min(v)<=width for v in observed.values())
                # Sharpness in the unrestricted completion class: construct witnesses
                # outside the grid as necessary. The lower witness is common to all rho.
                if width:
                    high=low.copy()
                    high[0,3]=m
                    assert closure(high,ones)==b
                    assert closure(high,rho)==closure(low,rho)
                    assert closure(high,cut)[0][3]==m
                    stats['positive_width_witnesses']+=1
                    if r>0:stats['positive_lower_endpoint_and_width']+=1
                    if rho[1] not in (0,D) or rho[2] not in (0,D):stats['fractional_witnesses']+=1
    print('worlds',len(grid)**len(edges),'distinct base matrices',len(groups))
    for k in sorted(stats): print(k,stats[k])
def count(x,y,g):
    c=1
    for i,v in enumerate(sorted(x,reverse=True)):
        c*=max(0,sum(u>=g*v for u in y)-i)
    return c
def perm_test():
    x=[1,2,4,8,16]; y=[.52,.99,2.1,3.98,7.90]
    M=min(a/b for a,b in zip(y,x))
    for eta in (.05,.25):
        g=exp(-4*eta)*M
        K=sum(all(a>=b*g for a,b in zip(p,x)) for p in permutations(y))
        assert K==count(x,y,g)
        print('constructed example',eta,'M',M,'raw bracket',M*exp(-2*eta),M*exp(2*eta),'K',K,'of',factorial(len(x)))
    # Enumerate assignments of backgrounds, include ties, fixed design with four doses.
    trials=0
    for x in ((1,2,4,8),(1,1,2,3)):
        for R in product((1,2,4,8),repeat=4):
            for z in (F(0),F(1,2),F(1),F(2)):
                false=[]
                for rp in permutations(R):
                    y=[max(z*a,b) for a,b in zip(x,rp)]
                    m=min(F(a,b) for a,b in zip(y,x))
                    if m>z:false.append(count(x,y,m))
                for k in range(25):
                    assert sum(v<=k for v in false)<=k
                trials+=1
    print('noiseless permutation orbits incl. ties',trials)
def design_reversal():
    # Normalized nuisance hB, hC are the contributions 0.8 Z_B, 0.8 Z_C before attenuation.
    x=[1,2,4,8,16]
    for hB,hC in [(9.6,.1),(.1,7.)]:
        for label,b,c in [('width',15/31,16/31),('targetB',1/3,2/3),('equal',.5,.5)]:
            m=max(b*.64,c*.60)
            assert m<=.4+1e-14 and abs(b+c-1)<1e-14
            y=[max(.50*u,.64*b*u,.60*c*u,hB*b,hC*c,.1) for u in x]
            eta=.02
            M=min(a/b for a,b in zip(y,x))
            g=exp(-4*eta)*M
            k=sum(all(a>=b*g for a,b in zip(p,x)) for p in permutations(y))
            assert k==count(x,y,g)
            assert exp(-2*eta)*M>.4
            print('background',hB,hC,label,'m',round(m,5),'p+',round(k/120,6),'positive' if k<=6 else 'abstain')
            if label!='equal':
                assert (k<=6)==((hB>hC)==(label=='targetB'))

if __name__=='__main__':
    test_graphs()
    perm_test()
    design_reversal()
    print('PASS')

