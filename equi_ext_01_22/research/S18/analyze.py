from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
D=pd.read_csv(out/'graphs.csv');L=pd.read_csv(out/'test_ledger.csv');C=pd.read_csv(out/'destinations.csv');S=pd.read_csv(out/'second.csv');O=pd.read_csv(out/'options.csv')
cell=['d','n','m'];unit=cell+['rep']
assert D.groupby('id').method.nunique().eq(24).all() and len(D)==128*24
assert (D[D.method.str.startswith('eq_')].second==D[D.method.str.startswith('eq_')].budget).all()
fields=['f1','recall','precision','tp','fp','second','hits']
u=D.groupby(['method']+cell)[fields].mean();u.to_csv(out/'macro_cells.csv')
u=u.groupby('method').mean();u.to_csv(out/'macro.csv')
print(u.round(5).to_string())
print('ties',L.tie.sum(),L.fit_tie.sum(),'budget',D.query('method=="one"').budget.sum(),'first',D.query('method=="one"')['first'].sum())
print('children',len(C),'mixed',C.mixed.sum(),'graphs',C.query('mixed==1').id.nunique(),'wrong first',sum(C.first_true==0),'wrong first among mixed',sum((C.first_true==0)&(C.mixed==1)))
print('options',len(O),'after nonpositive gain',sum(O.g1<=0),'above 1',sum(O.g1>1),'median p',C.p_first.median(),'mean p',C.p_first.mean(),'accuracy',C.first_true.mean())
def paired(delta):
 delta=delta.dropna()
 rng=np.random.default_rng(180629)
 a=[x.to_numpy() for _,x in delta.groupby(level=cell)]
 boot=np.mean([rng.choice(x,size=(5000,len(x))).mean(axis=1) for x in a],axis=0)
 return dict(cells=len(a),graphs=len(delta),estimate=np.mean([x.mean() for x in a]),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),greater=sum(delta>1e-10),same=sum(abs(delta)<=1e-10),less=sum(delta< -1e-10))
rows=[]
for metric in fields:
 df=D.pivot(index=unit,columns='method',values=metric)
 for prefix in ['eq_','op_','fixed_']:
  pairs=[(prefix+'adaptive',prefix+t) for t in ['static','hard','half','constant','mean','shuffle']]+[(prefix+'hard',prefix+'static'),(prefix+'constant',prefix+'static'),(prefix+'constant',prefix+'hard')]+[(prefix+t,c) for c in ['one','pen'] for t in ['adaptive','constant','static','hard']]
  for a,b in pairs:
   scale=100 if metric in ('f1','recall','precision') else 1
   rows.append(dict(metric=metric,a=a,b=b,**paired((df[a]-df[b])*scale)))
r=pd.DataFrame(rows);r.to_csv(out/'contrasts.csv',index=False)
print(r.query("metric=='f1' and (a in ['eq_adaptive','op_adaptive','op_static','eq_hard','eq_constant','op_constant'])").round(5).to_string(index=False))
cols=[x for x in C if x.startswith(('lr_','gain_','hit_'))]+['alternative']
U=C.query('mixed==1').groupby(unit)[cols].mean()
U.to_csv(out/'local.csv');print(U.groupby(level=cell).mean().mean())
loc=[]
for pre in ['lr_','gain_','hit_']:
 for a,b in [('multi','hard'),('adapt','hard'),('adapt','static'),('hard','static'),('multi','adapt'),('multi','static'),('multi','half')]:
  if pre+a in U:loc.append(dict(a=pre+a,b=pre+b,**paired((U[pre+a]-U[pre+b])*100)))
F=pd.DataFrame(loc);F.to_csv(out/'local_pairs.csv',index=False);print(F.round(4).to_string(index=False))
print(C.groupby(['mixed','first_true'])[['hit_static','hit_hard','hit_adapt','lr_static','lr_hard','lr_adapt','lr_multi']].agg(['size','mean']).round(4).to_string())
print('total hit counts')
print(D.groupby('method')[['second','hits']].sum())
