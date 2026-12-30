"""Session 6: exact arithmetic for two constructed examples. Python 3.10+."""
from fractions import Fraction as F
from math import factorial, prod, comb
from itertools import product, permutations
from functools import lru_cache

if not __debug__: raise RuntimeError("Enable assertions")
alpha=F(1,40)
def setup(vals): return tuple(map(F,vals))
X2=setup([1,2,4,'7.5',8,16])
X3=setup([1,2,4,14,15,16])
a2=setup(['.64','.60'])
a3=setup(['.54']*3)
tau2=F('.40')
tau3=F('.45')
bal2=setup(['.5','.5'])
bal3=(F(2,3),)*3
probe=setup(['.52','.65','.83'])
acts2=[(F(1,3),F(2,3)),(F(5,8),F(3,8))]
acts3=[tuple(F(1,3) if i==j else F(5,6) for i in range(3)) for j in range(3)]

@lru_cache(None)
def exact_p(x,y):
    m=min(v/u for u,v in zip(x,y))
    need=[m*u for u in sorted(x,reverse=True)]
    count=prod(max(0,sum(v>=t for v in y)-i) for i,t in enumerate(need))
    if len(x)==6:
        assert count==sum(all(v>=t for v,t in zip(p,need)) for p in permutations(y))
    return F(count,factorial(len(x)))

def stage(x,a,rho,j,h,c,tau):
    assert sum(1-b for b in rho)==1 and all(0<=b<=1 for b in rho)
    assert len(rho)==len(a) and max(b*r for b,r in zip(a,rho))<=tau
    y=tuple(max(c*u,F('.1'),*(r*max(b*u,h if t==j else F('.1')) for t,(b,r) in enumerate(zip(a,rho)))) for u in x)
    m=min(v/u for u,v in zip(x,y))
    p=exact_p(x,y)
    out='-' if m<=tau else ('+' if p<=alpha else '?')
    if out!='?': assert (out=='+')==(c>tau)
    return y,p,out
def two():
    for j in range(2):
        y,p,out=stage(X2,a2,bal2,j,F('9.6'),F('.5'),tau2)
        assert out=='?' and p==F(1,6)
        pooled=exact_p(X2*2,y*2)
        assert pooled==1/F(comb(12,2))<alpha
        tagged=[stage(X2,a2,r,j,F('9.6'),F('.5'),tau2) for r in acts2]
        assert tagged[j][1:]==(F(1,120),'+') and tagged[1-j][-1]=='?'
        print('2 mediators, dominant',j+1,'balanced',p,'focused',tagged[j][1],'repeat and pool',pooled)
def decode(y):
    hits=[i for i,v in enumerate(probe) if v*18<=y<=v*20]
    assert len(hits)==1
    return hits[0]
def three():
    tested=0
    for c in [F(0),F('.5')]:
        for j1,j2,h1,h2 in product(range(3),range(3),[18,19,20],[18,19,20]):
            y,p,out=stage(X3,a3,probe,j1,h1,c,tau3)
            assert len(set(y))==1 and p==1 and out=='?'
            assert decode(y[0])==j1
            for t,r in enumerate(acts3):
                y,p,out=stage(X3,a3,r,j2,h2,c,tau3)
                assert (out!='?')==(t==j2)
                if t==j2 and c>0: assert p==F(1,120)
                if t!=j2: assert p==1
                tested+=1
    print('3 mediators: checked final action cases',tested,'including zero direct effects')
    print('p, target same after probe, fixed different, fixed repeated, best fixed pair')
    for p in [F(1,3),F(1,2),F(3,5),F(4,5),F(1)]:
        mass={(j,k):(p if j==k else (1-p)/2)/3 for j,k in product(range(3),repeat=2)}
        assert sum(mass.values())==1
        fixed={(a,b):sum(w for (j,k),w in mass.items() if j==a or k==b) for a,b in product(range(3),repeat=2)}
        adaptive=sum(w for (j,k),w in mass.items() if j==k)
        assert adaptive==p and max(fixed.values())==fixed[0,1]==(3+p)/6
        assert fixed[0,0]==(2-p)/3
        print(', '.join(map(str,(p,adaptive,fixed[0,1],fixed[0,0],max(fixed.values())))))



def upper_check():
    # Adversarial witness for first actions on the exact 1/60 grid.
    # Not a proof for actions outside the grid. First arm sorted by symmetry.
    n0=n1=0
    for a,b,c in product(range(20,51),repeat=3):
        if not(a<=b<=c and a+b+c==120): continue
        r=tuple(F(t,60) for t in (a,b,c))
        if r[0]>=F(7,20):
            for j in range(3):
                assert stage(X3,a3,r,j,F(20),F(1,2),tau3)[2]=='?'
            n0+=1
        else:
            observations=[]
            for j in (1,2):
                h=15/r[j]
                assert 18<=h<=20
                observations.append(stage(X3,a3,r,j,h,F(1,2),tau3))
            assert observations[0]==observations[1] and observations[0][2]=='?'
            n1+=1
    print('sorted grid actions, first no success or two indistinguishable cases:',n0,n1)
    for j in range(3):
        # Counterexample to extending the guarantee to known amplitude H=20.
        r=setup(['.34','.827','.833'])
        y,_,out=stage(X3,a3,r,j,20,F(1,2),tau3)
        assert (out=='+')==(j==0)
        if j: assert y[0]==20*r[j]
    print('known amplitude hybrid checked')
def decision():
    # Average over ALL independent training histories via binomial counts.
    # Group identities are observed before any action. Latent causes are not.
    low, high=F(2,5),F(4,5)
    def score(p,q):
        return q*p+(1-q)*(3+p)/6
    baseline=F(3,5)
    oracle=(score(low,0)+score(high,1))/2
    assert oracle==F(41,60)
    print('two equally likely groups, baseline and known-p:',baseline,oracle)
    print('per-group n, probe freq low, probe freq high, success, swapped at test')
    for n in [1,5,10,20,50]:
        a,b=[sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1) if 5*k>3*n)
             for p in (low,high)]
        v=(score(low,a)+score(high,b))/2
        shifted=(score(high,a)+score(low,b))/2
        assert v==baseline+(b-a)/12 and v+shifted==2*baseline
        assert shifted<baseline<v<oracle
        print(n,*(format(float(x),'.9f') for x in (a,b,v,shifted)))
if __name__=='__main__':
    two()
    three()
    upper_check()
    decision()
    print('All finite checks passed. No model fitted.')
