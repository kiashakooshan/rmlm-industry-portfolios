"""Exact checks for the proposal. Python 3.10+, standard library.
Finite checks illustrate the proofs, not numerical estimates from data.
"""
from itertools import combinations, combinations_with_replacement, product
from fractions import Fraction as F
from math import comb
if not __debug__: raise RuntimeError("Do not use python -O")
u=F(5,6)
eps=F(1,50)
X=(1,2,4,14,15,16)
def limits(e):
    h=F(2,5)*(1-e)/(1+e)
    v=F(9,10)*u*(1-e)/(1+e)
    return h,4-2*u-2*h,4-u-v-2*h,4-u-3*h
def probs(p):
    q=(1-p)/5
    return (2-q)/6,(3*p+3*q)/6,(1+2*p+3*q)/6
def cost(a):
    return len(a)-sum(a)
def intervals(a,j,e):
    return 18*a[j]*(1-e),20*a[j]*(1+e)
def physical():
    tot=0
    for e in (F(0),eps,F(1,20),F(1,19)-F(1,100000)):
        h,b2,bh,b3=limits(e)
        print('epsilon, h, b2, bH, b3:',*[f'{float(z):.8f}' for z in (e,h,b2,bh,b3)])
        v=F(9,10)*u*(1-e)/(1+e)
        for B in (b2+F(1,100000),bh,bh+F(1,100000),b3):
            w=min((B-b2)/3,F(1,100))
            target=(u,u,h-w,h-w)
            pilot=(u,F(67,100),F(54,100),F(1,2))
            designs=[(target,0),(pilot,3)]
            if B>bh:
                d=min((B-bh)/4,F(1,100))
                designs.append(((u,v-d,h-d,h-d),2))
            for a,ranks in designs:
                assert cost(a)<=B and 0<=min(a)<=max(a)<=u and list(a)==sorted(a,reverse=True)
                for j in range(ranks-1):
                    assert intervals(a,j,e)[0]>intervals(a,j+1,e)[1]
                for S in combinations(range(4),2):
                    for H in product((18,19,20),repeat=2):
                        M=max(x*a[i] for i,x in zip(S,H))
                        hit=(S==(2,3) and ranks!=3)
                        if ranks!=3: assert (M*(1+e)<10)==hit
                        if ranks!=3: assert (M*(1-e)>10)==(not hit)
                        if ranks and not hit:
                            lo,hi=intervals(a,min(S),e)
                            assert lo<=M*(1-e)<=M*(1+e)<=hi
                        for c in [F(0),F(45,100),F(1,2),F(54,100)]:
                            y=max(16*c,16*F(54,100)*a[0],M,F(1,10))
                            if hit:
                                assert (y*(1+e)<8*(1-e))==(c<=F(45,100))
                                assert (y*(1-e)>=8*(1-e))==(c>=F(1,2))
                            tot+=1
    print('physical corner checks:',tot)
    # Explicit designs for the text, eps=2%
    a=(u,F(209,300),F(36,100),F(36,100))
    assert cost(a)==F(7,4) and intervals(a,0,eps)[0]>intervals(a,1,eps)[1]
    assert cost((u,u,F(11,30),F(11,30)))==F(8,5)
    assert 8*(1-F(1,19))==F('7.2')*(1+F(1,19))
def adversary():
    # Sorted lattice grid with spacing 1/60. Verify upper-bound witnesses.
    n=nmerge=0
    h,b2,bh,b3=limits(eps)
    for row in combinations_with_replacement(range(51),4):
        if sum(row)<120:continue
        a=tuple(F(x,60) for x in row[::-1])
        B=cost(a)
        assert B<b3
        first=next((i for i,v in enumerate(a) if v<h),4)
        assert first>=2
        if B<=b2: assert first>=3
        for j in range(min(first,3)):
            m=20*a[j]
            z=max(m,8)*(1-eps)
            assert (1-eps)*max(8,m)<=z<=(1+eps)*m
        if first==2 and B<=bh:
            z=max(18*a[0],20*a[1])*(1-eps)
            assert (1+eps)*20*a[1]>=z
            H1=max(F(18),20*a[1]/a[0])
            assert 18<=H1<=20 and z==H1*a[0]*(1-eps)
            assert min(18*a[0],20*a[1])>=8
            nmerge+=1
        n+=1
    print('sorted actions (step 1/60, B<=2) and forced mergers:',n,nmerge)
    assert nmerge>0
def best(m,p):
    pairs=tuple(combinations(range(m),2))
    N=len(pairs)
    mass={(s,t):(p if s==t else (1-p)/(N-1))/N for s,t in product(pairs,repeat=2)}
    assert sum(mass.values())==1
    fixed=max(sum(w for (s,t),w in mass.items() if s==x or t==y) for x,y in product(pairs,repeat=2))
    def branch(partition,hit):
        # Optimize second target separately for every observed class.
        value=sum(w for (s,t),w in mass.items() if hit and s==pairs[-1])
        for j in set(partition):
            value+=max(sum(w for (s,t),w in mass.items() if partition[pairs.index(s)]==j
                           and not (hit and s==pairs[-1]) and t==y) for y in pairs)
        return value
    ranks=[s[0] for s in pairs]
    return fixed,branch(ranks,False),branch(ranks,True),branch([0]*N,True)
def enumeration():
    for p in (F(1,6),F(3,10),F(1,2),F(6,11),F(4,5),F(1)):
        v=best(4,p)
        assert v[:3]==probs(p) and v[3]==v[0]
        assert (v[1]>v[0])==(p>F(6,11))
        print('p, fixed, pilot, hybrid, merged:', *v_as_str([p,*v]))
        if p>=F(1,3):
            a,b,c,d=best(3,p)
            assert a==c==d==(3+p)/6 and b<=a
def v_as_str(values): return [str(x) for x in values]
def learning():
    lo,hi=F(3,10),F(4,5)
    f1,v1,_=probs(lo)
    f2,v2,_=probs(hi)
    assert (f1+v2)/2==F(365,1000)
    assert max((f1+f2)/2,(v1+v2)/2)==F(32,100)
    print('per group n, choice rate low/high, stable, swapped')
    for n in (5,10,20,50,100):
        a,b=[sum(comb(n,k)*v**k*(1-v)**(n-k) for k in range(n+1) if k*22>7*n) for v in (v1,v2)]
        def score(x,y):return ((1-x)*f1+x*v1+(1-y)*f2+y*v2)/2
        print(n,*(f'{float(z):.7f}' for z in (a,b,score(a,b),score(b,a))))
if __name__=='__main__':
    physical()
    adversary()
    enumeration()
    learning()
    print('All checks passed. No training or project data.')
