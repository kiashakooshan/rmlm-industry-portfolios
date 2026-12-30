"""Post-hoc decision leverage. No training. Optimistic certificates for the affine interpolation family."""
from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
def intervals(u,v):
 # Solve u_i + w*(v_i-u_i) >= u_b+w*(v_b-u_b) for every b, including ties.
 tol=1e-12
 ans=[]
 for i in range(len(u)):
  lo=0.;hi=1.
  for a,b in zip(u,v):
   d=(v[i]-u[i])-(b-a);b0=a-u[i]-tol
   if d==0:
    if b0>0:lo=2.
   elif d>0:lo=max(lo,b0/d)
   else:hi=min(hi,b0/d)
  ans.append((lo,hi))
 return ans
O=pd.read_csv(out/'options.csv',float_precision='round_trip')
D=pd.read_csv(out/'destinations.csv');S=pd.read_csv(out/'second.csv')
G=pd.read_csv(out/'graphs.csv');M=D.set_index(['id','j'])
H=S[S.method=='eq_hard'].set_index(['id','j'])
R=[]
for (gid,j),q in O.groupby(['id','j']):
 u=q.static.to_numpy();v=q.hard.to_numpy();y=q.truth.to_numpy().astype(bool)
 iv=intervals(u,v)
 pts=[0.,.5,1.]
 for a,b in iv:
  if a<=b:pts.append((a+b)/2)
 for w in pts:
  z=u*(1-w)+v*w;i=z.argmax();lo,hi=iv[i];assert lo-1e-10<=w<=hi+1e-10
 d=M.loc[gid,j];sel=(gid,j) in H.index
 if sel:assert H.loc[gid,j].i==d.pick_hard
 full=any(ok and x<=b for ok,(x,b) in zip(y,iv))
 high=any(ok and max(.5,x)<=b for ok,(x,b) in zip(y,iv))
 assert full>=high>=int(d.hit_hard)
 assert full>=int(d.hit_static) and high>=int(d.hit_adapt)
 R.append(dict(id=gid,j=j,selected=int(sel),first=int(d.first_true),any_true=int(y.any()),hard_hit=int(d.hit_hard),reachable=int(full),upper_half=int(high),flip=int(d.pick_static!=d.pick_hard),a_flip=int(d.pick_adapt!=d.pick_hard),adaptive_hit=int(d.hit_adapt)))
R=pd.DataFrame(R);R.to_csv(out/'feasible.csv',index=False)
print('all destinations');print(R.iloc[:,2:].sum())
print('selected by hard');print(R[R.selected==1].iloc[:,2:].sum())
print('wrong hard by first correctness')
print(R[(R.selected==1)&(R.hard_hit==0)].groupby('first')[['selected','any_true','reachable','upper_half']].sum())
P=G[G.method=='eq_hard'].set_index('id')
A=G[G.method=='one'].set_index('id')
W=R.groupby('id')[['any_true','reachable','upper_half','hard_hit']].sum().reindex(P.index,fill_value=0)
W2=R[R.selected==1].groupby('id')[['any_true','reachable','upper_half','hard_hit']].sum().reindex(P.index,fill_value=0)
assert (W2.hard_hit==P.hits).all()
for label,Z in [('fixed destinations',W2),('free destinations',W)]:
 print(label)
 for col in Z:
  cap=Z[col].clip(upper=P.budget)
  inc=2*(cap-P.hits)/(P.pred+(A.tp/A.recall).round())
  print(col,int(cap.sum()),'mean F1 upper improvement in pp',100*inc.mean())
for x,y in [('eq_adaptive','eq_hard'),('eq_adaptive','eq_static'),('eq_constant','eq_hard'),('op_adaptive','op_hard')]:
 a=S[S.method==x];b=S[S.method==y]
 e=a.merge(b,on=['id','j'],how='outer',suffixes=('_x','_y'),indicator=True)
 e['change']=e.hit_x.fillna(0)-e.hit_y.fillna(0)
 print(x,y,'identical pairs',sum(e.i_x==e.i_y),'identical graphs',len(P)-e[e.i_x!=e.i_y].id.nunique())
 print(e[e.i_x!=e.i_y].groupby('_merge',observed=True).change.agg(['size','sum']))
print('observed static-hard and adaptive-hard top changes by first and mixed')
print(D.assign(hs=D.pick_static!=D.pick_hard,ah=D.pick_adapt!=D.pick_hard,credit=D.hit_adapt-D.hit_hard).groupby(['first_true','mixed'])[['hs','ah','credit']].sum())
print('eligible graph counts for mixed local diagnostics')
print(D[D.mixed==1].groupby(['d','n','m']).id.nunique())
