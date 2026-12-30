"""Standard library. Run inside S21 with sibling S19, or session21 with sibling session19."""
import csv,statistics,itertools
from fractions import Fraction as F
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent.parent
pilot=next(p for s in ('S19','session19') if (p:=root/s/'results'/'pilot').exists())
def read(n):
    with open(pilot/n) as f:return list(csv.DictReader(f))
G={r['id']:r for r in read('graphs.csv') if r['method']=='hgb'}
nodes=defaultdict(list)
for r in read('nodes.csv'):nodes[r['id']].append(r)
assert len(G)==128 and G.keys()==nodes.keys()
A=[];B=[];D=[]
for i,g in G.items():
    rs=nodes[i];d=int(g['d']);assert len(rs)==d and len({r['j'] for r in rs})==d
    p,t,h,m=map(int,[g['base_pred'],g['base_tp'],g['truth'],g['initial_hits']])
    L=sum(int(r['parent_flag']) for r in rs); K=sum(int(r['mask_flag']) for r in rs)
    assert h-t==sum(int(r['missing']) for r in rs)
    assert h-m==sum(int(r['outside']) for r in rs)
    assert all(int(r['mask_flag'])<=int(r['parent_flag']) for r in rs)
    U=F(2*p,2*p+L) if p else F(0 if L else 1)
    V=F(8*d,8*d+K); truth=F(2*t,p+h); oracle=F(2*m,m+h)
    bad=any((int(r['parent_flag']) and not int(r['missing'])) or (int(r['mask_flag']) and not int(r['outside'])) for r in rs)
    A.append((U,truth,L,L>0,U<truth,bad));B.append((V,oracle,K,K>0,V<oracle,K>d))
    D.append((i,p,L,float(U),float(truth),4*d,K,float(V),float(oracle),int(bad)))
with open(Path(__file__).with_name('audit.csv'),'w',newline='') as f:
    w=csv.writer(f);w.writerow('id,p,L_parent,U_parent,F1_initial,k,L_mask,U_mask,oracle_mask,any_wrong_alert'.split(','));w.writerows(D)
for label,vals in [('initial graph',A),('4d mask',B)]:
    z=list(zip(*vals))
    print(label,'mean bound/reference',*[round(float(statistics.mean(v)),7) for v in z[:2]],'alerts/nonvacuous/violations/extra',*[sum(v) for v in z[2:]])
# Fixed-plan null direction. A, C denote first/second exact target pairs.
P=list(map(frozenset,itertools.combinations(range(5),2)))
for a,c in itertools.product(P,repeat=2):
    s=next(s for s in P if s!=a and not s&c)
    other=next(w for w in P if w!=c and not w&s)
    assert (s==a or c==c) != (s==a or other==c)
    assert all((c==t)==(other==t) for t in P if t&s)
print('100 fixed-plan indistinguishability witnesses under binary law')
# Two different states, one identical realized actuator vector for both, and one shared six-reading vector.
hi=F(5,6);mid=F(17,24);lo=F(3,8)
def witness(nom,rho,u,v):
    delta=max(abs(x/y-1) for x,y in zip(rho,nom))
    assert max(rho)<=hi and sum(1-x for x in rho)<=2
    def output(x,S,H):
        return max([F('.45')*x,F('.1')]+[r*max(F('.54')*x,H if j in S else F('.1')) for j,r in enumerate(rho)])
    low=[];high=[]
    for x in [1,2,4,14,15,16]:
        a=output(x,u,18);b=output(x,v,20)
        low.append(F('.98')*max(a,b));high.append(F('1.02')*min(a,b))
    assert max(low)<=min(high)
    print('delta,cost,common interval all 6',float(delta),float(sum(1-x for x in rho)),float(max(low)),float(min(high)))
nom=[hi,F('.71'),F('.61'),F('.525'),F('.525')]
a=F('.003')
witness(nom,[hi,F('.71'),F('.61')*(1-a),F('.525')*(1+a),F('.525')],{2,4},{3,4})
b=F('.01')
witness([lo,lo,mid,mid,hi],[lo,lo,mid*(1+b),mid+(hi-mid)*b,hi*(1-b)],{0,4},{0,2})
for a,b in [('10.7604','10.71'),('14.70','14.45')]:
    print('loss of strict separation at',(F(a)-F(b))/(F(a)+F(b)),float((F(a)-F(b))/(F(a)+F(b))))
