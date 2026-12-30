from pathlib import Path
import math,os
import numpy as np,pandas as pd
out=Path(os.environ.get('OUTPUT','rerun'))
df=pd.read_csv(out/'evaluation.csv');sub=pd.read_csv(out/'subsets.csv')
cell=['d','n','m'];unit=cell+['rep'];le=pd.read_csv(out/'test_ledger.csv')
assert len(df)==96*35 and len(sub)==96*64
assert df.groupby('id').method.nunique().eq(35).all()
assert df[df.method.str.startswith('equal_')].groupby('id').added.nunique().eq(1).all()
print('graphs, ties, rejected candidates, true, mixed',len(le),le.tie.sum(),le['count'].sum(),le.true.sum(),df.query('method=="sga"').mixed.sum())
def macro(src,output):
 h=src.groupby(['method']+cell)[['top','auc','f1','recall','precision','added','hits','removed']].mean()
 h.to_csv(out/(output+'_cells.csv'))
 a=h.groupby('method').mean()
 a['n_rank']=src.groupby('method').top.count()
 a['n_modified']=src.assign(modd=(src.added+src.removed)>0).groupby('method').modd.sum()
 a.to_csv(out/(output+'.csv'))
 return a
main=macro(df,'balanced');sums=macro(sub,'subset_balanced')
print(main.round(5).to_string())
contrasts=[('sga',b) for b in ['base','by_n','global','raw44','s','sg','sge','sgp','se','sa']]+[('sgea','sge'),('sgea','sga'),('sg','s'),('sge','se'),('sa','se'),('se','s'),('sge','sg'),('by_n','base'),('by_n','global'),('sge','by_n'),('tuned_sga','by_n'),('tuned_sge','by_n'),('tuned_sga','tuned_sge'),('tuned_sgea','tuned_sge'),('tuned_sga','tuned_gain'),('tuned_sga','sga')]+[('equal_sga','equal_'+t) for t in ['gain','sge','sg','se','sa','raw44','sgp']]+[('equal_sgea','equal_sge'),('equal_sge','equal_se')]
def stat(delta):
 delta=delta.dropna()*100
 rng=np.random.default_rng(2160527);rep=[];v=[]
 for _,s in delta.groupby(level=cell):
  v.append(s.mean());rep.append(rng.choice(s.to_numpy(),(5000,len(s))).mean(axis=1))
 assert len(rep)==8
 lo,hi=np.percentile(np.mean(rep,axis=0),[2.5,97.5])
 return dict(graphs=len(delta),pp=np.mean(v),low=lo,high=hi,win=(delta>1e-10).sum(),tie=(delta.abs()<=1e-10).sum(),loss=(delta< -1e-10).sum())
rows=[];effects=[]
for metric in ['f1','top','auc','precision','recall']:
 p=df.pivot(index=unit,columns='method',values=metric)
 for a,b in contrasts:
  if p[a].notna().sum() and p[b].notna().sum():
   rows.append(dict(metric=metric,a=a,b=b,**stat(p[a]-p[b])))
 if metric not in ['f1','top','auc']:continue
 u=sub.pivot(index=unit,columns='method',values=metric)
 for j,label in [(0,'sg'),(63,'sga')]:np.testing.assert_allclose(p[label],u[j],equal_nan=True)
 names=['benefit','harm','support','peak','active','masked']
 phi=[]
 for i,feature in enumerate(names):
  effects_i=[(u[m+(1<<i)]-u[m])/(6*math.comb(5,m.bit_count())) for m in range(64) if not m>>i&1]
  marginal=sum(effects_i);phi.append(marginal)
  for kind,change in [('shapley',marginal),('only',u[1<<i]-u[0]),('drop',u[63]-u[63-(1<<i)])]:
   effects.append(dict(metric=metric,kind=kind,feature=feature,**stat(change)))
 np.testing.assert_allclose(sum(phi),u[63]-u[0],atol=1e-12,equal_nan=True)
c=pd.DataFrame(rows);e=pd.DataFrame(effects)
c.to_csv(out/'paired.csv',index=False);e.to_csv(out/'attribution.csv',index=False)
print(c.query("metric=='f1' or (metric=='top' and a in ['sga','sgea','sge'])").round(4).to_string(index=False))
print(e.query("metric=='f1' or (metric=='top' and kind=='shapley')").round(4).to_string(index=False))
