"""Post-hoc upper bounds. Labels for diagnostics only. No ranking or fitting."""
from generate import *
import pandas as pd
rr=[]
df=pd.read_csv(out/'graphs.csv').set_index(['id','method'])
for q in cache(1):
 T=q['T'];A=q['A'];M=q['mask'];m=q['meta'];d=m['d'];t=T.sum();tp=(T&A).sum();a=A.sum()
 legal=M&~A&~reach(A).T&(A.sum(0)<10)[None,:]
 E=np.zeros_like(A)
 for i,j in q['edges']:E[i,j]=True
 assert (E<=legal).all()
 P=E&T
 steps=[int((T&~A).sum()),int((T&~A&M).sum()),int((T&legal).sum()),int(P.sum()),int(P.any(0).sum())]
 assert all(x>=y for x,y in zip(steps,steps[1:]))
 r={k:m[k] for k in ['id','d','n','m','rep']}
 r.update(t=t,tp=tp,a=a,initial_missing=steps[0],outside=steps[0]-steps[1],illegal=steps[1]-steps[2],not_positive=steps[2]-steps[3],same_child=steps[3]-steps[4],max_add=steps[4])
 def ceiling(k):return 2*(tp+k)/(t+a+k)
 for k,x in zip(['all_missing','masked','legal','positive','one'],steps):r['ub_'+k]=ceiling(x)
 for tag in ['op_full','eq_full','eq_net','allpen','allbase']:
  row=df.loc[m['id'],tag];r[tag]=row.f1
  if tag in ['eq_full','eq_net','op_full']:
   b=int(row.added);r['ub_'+tag]=2*(tp+min(b,steps[-1]))/(t+a+b)
   assert row.f1<=r['ub_'+tag]+1e-12 and row.f1<=r['ub_one']+1e-12
 r['allpen_beats_bound']=r['allpen']>r['ub_one']+1e-12
 r['allbase_beats_bound']=r['allbase']>r['ub_one']+1e-12
 rr.append(r)
D=pd.DataFrame(rr);D.to_csv(out/'bounds.csv',index=False)
print(D.iloc[:,5:].mean());print(D.iloc[:,5:14].sum())
print(D.groupby(['n','m'])[['ub_positive','ub_one','op_full','allpen','allpen_beats_bound']].mean())
