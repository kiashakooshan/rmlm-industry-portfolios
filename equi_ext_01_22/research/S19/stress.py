from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun/pilot')
cell=['d','n','m'];unit=cell+['rep']
def paired(delta):
 delta=delta.dropna();rng=np.random.default_rng(190629)
 A=[x.to_numpy() for _,x in delta.groupby(level=cell)]
 v=np.mean([rng.choice(x,size=(5000,len(x))).mean(axis=1) for x in A],axis=0)
 return dict(cells=len(A),graphs=len(delta),estimate=np.mean([x.mean() for x in A]),lo=np.quantile(v,.025),hi=np.quantile(v,.975),greater=sum(delta>1e-10),same=sum(abs(delta)<=1e-10),less=sum(delta< -1e-10))
D=pd.read_csv(out/'graphs.csv');Z=pd.read_csv(out/'stress.csv')
W=pd.concat([D.assign(arm='regular_'+D.method),Z.assign(arm='stress_'+Z.method)])
print(W.groupby('arm')[['f1','recall','precision','mask_recall','tie','tp','pred']].mean().round(6).to_string())
rows=[]
for metric in ['f1','recall','precision']:
 p=W.pivot(index=unit,columns='arm',values=metric)
 for a,b in [('stress_full','stress_control'),('stress_full','stress_hgb'),('stress_control','stress_hgb'),('regular_full','stress_wide7'),('regular_hgb','stress_wide7'),('regular_full','stress_hgb')]:
  rows.append(dict(metric=metric,a=a,b=b,**paired((p[a]-p[b])*100)))
F=pd.DataFrame(rows);F.to_csv(out/'stress_pairs.csv',index=False)
print(F.round(6).to_string(index=False))
