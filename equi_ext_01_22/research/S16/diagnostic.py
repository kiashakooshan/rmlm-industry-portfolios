"""Exploratory post-hoc identity and mechanism checks. No new fits or tuning on test."""
import math
from methods import *
import pandas as pd
train=cache(0)
coef=[]
for name,cc in [('sg+harm',cols['sg']+[48]),('sga',cols['sga']),('sge',cols['sge']),('sgea',cols['sgea'])]:
 x=np.vstack([q['F'][:,cc] for q in train]);y=np.concatenate([q['y'] for q in train]);w=np.concatenate([np.full(len(q['y']),1/len(q['y'])) for q in train if len(q['y'])]);w/=w.mean()
 sc=StandardScaler().fit(x,sample_weight=w)
 lr=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(sc.transform(x),y,sample_weight=w)
 for k,c in enumerate(cc):
  coef.append(dict(method=name,column=c,beta_std=lr.coef_[0,k]))
write('coefficients.csv',coef)
rows=[]
for q in cache(1):
 m=q['meta'];d=m['d'];n=m['n'];X,T=sim(d,n,m['m'],np.random.default_rng(np.random.SeedSequence(list(map(int,m['id'].split('_'))))))
 assert sha(X.tobytes())==m['xhash'] and np.array_equal(T,q['T'])
 z,b,P=prep(X);k=len(z)
 for h,(i,j) in enumerate(q['edges']):
  B=b[j];y=z[:,j];p=P[j,i];ps=np.flatnonzero(q['A'][:,j])
  f=np.maximum(B,P[j,ps].max(0)) if len(ps) else B
  hurt=np.maximum(np.abs(y-np.maximum(f,p))-np.abs(y-f),0.)
  overshoot=p>y+1e-12
  assert ((hurt<=1e-12)|overshoot).all()
  assert overshoot.sum()<=math.ceil(.05*(k-1))
  assert np.isclose(q['F'][h,48],hurt.sum()/(np.abs(y-B).sum()+1e-12))
  assert np.allclose(hurt,np.maximum(0,p-y-np.abs(y-f)))
  rows.append(dict(id=m['id'],d=d,n=n,m=m['m'],i=i,j=j,k=k,truth=int(T[i,j]),parents=len(ps),bound=math.ceil(.05*(k-1)),overshoot=overshoot.sum(),damage_rows=(hurt>1e-12).sum(),harm=q['F'][h,48],harm_empty=q['F'][h,60]))
v=pd.DataFrame(rows);v.to_csv(out/'damage.csv',index=False)
print(v.groupby(['n','truth']).agg(num=('k','size'),mean_k=('k','mean'),bound=('bound','mean'),violations=('overshoot','mean'),mean_damage_rows=('damage_rows','mean'),median_damage_rows=('damage_rows','median'),median_harm=('harm','median'),zero=('harm',lambda a:(a<1e-12).mean())).to_string())
print('no damage',sum(v.harm<1e-12), 'unchanged',sum(abs(v.harm-v.harm_empty)<1e-12),'no parents',sum(v.parents==0))
print(v.groupby('truth').agg(num=('k','size'),zero=('harm',lambda a:(a<1e-12).mean()),median_harm=('harm','median'),mean_harm=('harm','mean'),median_empty=('harm_empty','median')))
df=pd.read_csv(out/'evaluation.csv')
comp=df.pivot(index=['d','n','m','rep'],columns='method',values='f1')*100
print('context minus by_n and sg per cell')
print((comp[['sga','by_n','sg','sge']].groupby(level=['d','n','m']).mean()).round(3))
print('sga-by_n by m and n')
print((comp.sga-comp.by_n).groupby(level=['m','n']).mean())
print('pooled counts')
print(df[df.method.isin(['sga','by_n','sge','base','tuned_sga','sg'])].groupby('method')[['tp','pred','added','hits']].sum())
