import pandas as pd,numpy as np,sys
from pathlib import Path
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
D=pd.read_csv(out/'graphs.csv');N=pd.read_csv(out/'nodes.csv');cell=['d','n','m'];unit=cell+['rep']
fields=['f1','recall','precision','mask_recall','reserve_hits','reserve_kept','reserve_tp','overlap','fp','truth']
D['fp']=D.pred-D.tp
u=D.groupby(['method']+cell)[fields].mean();u.to_csv(out/'cells.csv')
g=u.groupby('method').mean();g.to_csv(out/'macro.csv');print(g.round(6).to_string())
print('pooled');print(D.groupby('method')[['reserve_hits','reserve_tp','reserve_kept','initial_hits','frontier_hits','truth','overlap','tie','tie4']].sum().to_string())
def paired(delta):
 delta=delta.dropna();rng=np.random.default_rng(190629)
 A=[x.to_numpy() for _,x in delta.groupby(level=cell)]
 v=np.mean([rng.choice(x,size=(5000,len(x))).mean(axis=1) for x in A],axis=0)
 return dict(cells=len(A),graphs=len(delta),estimate=np.mean([x.mean() for x in A]),lo=np.quantile(v,.025),hi=np.quantile(v,.975),greater=sum(delta>1e-10),same=sum(abs(delta)<=1e-10),less=sum(delta< -1e-10))
rows=[]
for metric in fields[:7]:
 p=D.pivot(index=unit,columns='method',values=metric)
 for a,b in [('full','control'),('full','hgb'),('full','random'),('control','hgb')]:
  rows.append(dict(metric=metric,a=a,b=b,**paired((p[a]-p[b])*(100 if metric in fields[:4] else 1))))
print('status x coverage');print(pd.crosstab(N.kind,N.true_frontier>0))
aucs=[]
for id,z in N.groupby('id'):
 a=z[z.kind=='outside'];b=z[z.kind=='complete']
 if not len(a)*len(b):continue
 r={k:z.iloc[0][k] for k in unit}
 for method in ['hgb','control','full']:
  v=method+'_score';diff=a[v].to_numpy()[:,None]-b[v].to_numpy()[None,:]
  r[method]=np.mean((diff>0)+.5*(diff==0))
 aucs.append(r)
Y=pd.DataFrame(aucs).set_index(unit);Y.to_csv(out/'node_auc.csv')
print(Y.groupby(level=cell).mean().round(4));print(Y.groupby(level=cell).mean().mean())
for a,b in [('full','control'),('full','hgb'),('control','hgb')]:
 rows.append(dict(metric='node_auc',a=a,b=b,**paired((Y[a]-Y[b])*100)))
F=pd.DataFrame(rows);F.to_csv(out/'paired.csv',index=False)
print(F.round(5).to_string(index=False))
for typ,miss in [('parent','missing'),('mask','outside')]:
 print(typ,'count',pd.crosstab(N[miss]>0,N[typ+'_flag']))
 print('graphs with any false flag',N[(N[miss]==0)&(N[typ+'_flag']==1)].id.nunique())
print('cell differences F1')
q=u.f1.unstack('method');print((q.sub(q.hgb,axis=0)*100).round(3))
