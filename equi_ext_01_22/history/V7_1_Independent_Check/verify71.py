"""Public development only. Pass the original Benchmark II and frozen challenge submission ZIPs."""
from pathlib import Path
import numpy as np,pandas as pd,sys,io,zipfile,hashlib,joblib
from scipy.stats import rankdata
from pilot import features,scores,mask_top
root=Path(__file__).parent
def sha(x):return hashlib.sha256(x).hexdigest()
z=zipfile.ZipFile(sys.argv[1])
model=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(sys.argv[2]).read('model.zip'))).read('models.joblib')
assert sha(model)=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
models=joblib.load(io.BytesIO(model))
ledger=pd.read_csv(z.open('ledger.csv'))
rows=[];control=[]
for r in ledger.query("partition=='development' and scenario in ['reference','small','weak']").itertuples():
 def arr(k):
  data=z.read('development/'+r.id+'/'+k+'.csv')
  assert sha(data)==getattr(r,k+'_sha256')
  return np.loadtxt(io.BytesIO(data),delimiter=',')
 X=arr('X')
 S=scores(features(X),models)
 M=arr('minimal').astype(bool);d=len(M);ij=np.triu_indices(d,1)
 path=M.copy()
 for k in range(d):path|=path[:,[k]]&path[[k],:]
 assert not path.diagonal().any()
 direct=(M|M.T)[ij];ind=(path|path.T)[ij]&~direct
 common=(path.T@path)[ij]&~ind&~direct
 other=~(direct|ind|common)
 cats=[direct,ind,common,other]
 assert (np.sum(cats,axis=0)==1).all()
 for method in ['context_HGB','CTS']:
  s=S[method];v=np.maximum(s,s.T)[ij]
  # Evaluation-only negative control. Rank only nonadjacent pairs, hold their count fixed.
  if r.m==4:
   for take in [1,2,3]:
    f=v[~direct];count=take*d
    assert len(f)>=count
    cut=np.partition(f,-count)[-count]
    fixed=f>cut+1e-12;band=(f>=cut-1e-12)&~fixed
    w=fixed.astype(float)+band*((count-fixed.sum())/band.sum())
    assert np.isclose(w.sum(),count)
    control.append(dict(id=r.id,d=d,scenario=r.scenario,method=method,take=take,**{name:w[cat[~direct]].sum()/count for name,cat in zip(['indirect','common','other'],cats[1:])}))
  for b in [1,2,4,5,8]:
   mask=mask_top(s,b*d)[ij];cut=np.partition(v,-b*d)[-b*d]
   fixed=v>cut+1e-12;band=mask&~fixed
   w=fixed.astype(float)+band*((b*d-fixed.sum())/band.sum())
   assert np.isclose(w.sum(),b*d)
   a,e,c,u=[w[k].sum() for k in cats]
   rows.append(dict(id=r.id,d=d,m=int(r.m),scenario=r.scenario,method=method,b=b,actual=mask.sum(),recall=mask[direct].mean(),equal_recall=w[direct].mean(),direct=a,indirect=e,common=c,other=u,common_share_errors=c/(c+e+u) if c+e+u>1e-10 else np.nan,eligible_common=common.sum(),eligible_indirect=ind.sum(),eligible_direct=direct.sum()))
df=pd.DataFrame(rows)
assert len(df)==540
df.to_csv(root/'development.csv',index=False)
p=df.pivot(index=['id','m','b','scenario','d'],columns='method')
g=p.xs('context_HGB',axis=1,level=1)-p.xs('CTS',axis=1,level=1)
g.to_csv(root/'paired.csv')
print(g.groupby(['m','b'])[['recall','equal_recall']].mean().to_string())
k=df.query('m==4 & b==5')
print(k.groupby('method').mean(numeric_only=True).T)
a=g.query('m==4 & b==5')
print((a.direct>0).sum(),(a.common<0).sum(),(a.common_share_errors<0).sum())
print(a.groupby('d')[['common','direct','indirect','other','common_share_errors']].mean())
print(k.groupby(['method','d'])[['common_share_errors']].mean())

c=pd.DataFrame(control)
c.to_csv(root/'nonedges.csv',index=False)
print(c.groupby(['take','method'])[['common','indirect','other']].mean())
x=c.pivot(index=['take','id','d'],columns='method',values='common')
print((x.context_HGB-x.CTS).groupby('take').agg(['mean',lambda a:(a<0).sum(),lambda a:(a==0).sum(),lambda a:(a>0).sum()]))
