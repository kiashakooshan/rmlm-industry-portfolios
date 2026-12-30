"""Run python check.py graphs.csv, using S19/results/pilot/graphs.csv. Standard library only."""
import sys,csv,collections
from fractions import Fraction as F
from statistics import mean
with open(sys.argv[1], newline='') as f:
    data=list(csv.DictReader(f))
D={(r['id'],r['method']):r for r in data}
ids=sorted(set(k[0] for k in D))
assert len(ids)==128 and len(D)==len(data)==512
def get(i,m):
    r=D[i,m]
    T,t,A,h1,h2,r2=map(int,[r[z] for z in ['truth','tp','pred','initial_hits','reserve_hits','reserve_tp']])
    H=h1+h2
    g=lambda a:F(2*a,T+a)
    v=F(2*t,T+A)
    assert t<=H<=T and t<=A and abs(float(v)-float(r['f1']))<1e-10
    assert abs(float(F(H,T))-float(r['mask_recall']))<1e-10
    return [F(H,T),g(H),g(H)-g(t),g(t)-v,v,T,H,t,A-t,t-r2,r2]
sign=lambda z:int(z>0)-int(z<0)
M=collections.Counter()
Z=[]
for i in ids:
    a,b=get(i,'full'),get(i,'control')
    diff=[x-y for x,y in zip(a,b)]
    Z.append(diff)
    assert diff[1]-diff[2]-diff[3]==diff[4]
    M[sign(diff[0]),sign(diff[4])]+=1
print('Direction counts (change in coverage, change in F1)',M)
print('Rows are macro % for coverage, uncapped ceiling, missing true edge gap, false positive gap, F1')
print('Then pooled counts for T,H,t,FP,correct inside 4d,correct inside extra d')
def report(rows):
    return [round(100*float(mean(q)),6) if j<5 else sum(q) for j,q in enumerate(zip(*rows))]
for m in ['hgb','control','full']:
    print(m,report([get(i,m) for i in ids]))
print('full - control',report(Z))
assert [M[1,j] for j in [1,0,-1]]==[14,47,7]
assert report(Z)[6:]==[147,15,1,-5,20]
for m in ['control','full']:
    print('190628_1_32_64_4_7',m,get('190628_1_32_64_4_7',m)[5:])
