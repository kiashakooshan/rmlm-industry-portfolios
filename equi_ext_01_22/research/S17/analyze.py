from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
D=pd.read_csv(out/'graphs.csv');L=pd.read_csv(out/'test_ledger.csv');C=pd.read_csv(out/'candidates.csv')
cell=['d','n','m'];unit=cell+['rep']
assert D.groupby('id').method.nunique().eq(25).all() and len(D)==96*25
assert D[D.method.str.startswith('eq_')].groupby('id').added.nunique().eq(1).all()
fields=['f1','recall','precision','fpd','tp','fp','added','hits','indirect','reverse_path','shared_only','other','top','auc']
def macro(df,s):
 z=df.groupby(['method']+cell)[fields].mean()
 z.to_csv(out/(s+'_cells.csv'));h=z.groupby('method').mean();h.to_csv(out/(s+'.csv'))
 print(h[['f1','recall','precision','fpd','added','hits','top']].round(5).to_string())
macro(D,'macro')
print('test cases',len(L),'candidates',len(C),'true',L.pos.sum(),'no hold',sum(L.k_hold==0),'ambiguous by arm',D.tie.sum())
print('mixed destinations and graphs',D.query('method=="fixed_full"').mixed.sum(),D.query('method=="fixed_full"').top.count())
def paired(delta):
 delta=delta.dropna()
 rng=np.random.default_rng(170629)
 a=[x.to_numpy() for _,x in delta.groupby(level=cell)]
 assert len(a)==8
 boot=np.mean([rng.choice(x,size=(5000,len(x))).mean(axis=1) for x in a],axis=0)
 return dict(estimate=np.mean([x.mean() for x in a]),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),greater=sum(delta>1e-10),same=sum(abs(delta)<=1e-10),less=sum(delta< -1e-10))
rows=[]
methods=['net','empty','pure','sg','in','both']
for metric in fields:
 df=D.pivot(index=unit,columns='method',values=metric)
 for prefix in ['eq_','op_','fixed_']:
  pairs=[(prefix+'full',prefix+t) for t in methods]+[(prefix+'net',prefix+t) for t in ['sg','in']]
  if prefix!='eq_':pairs+=[(prefix+t,c) for c in ['fitpen','allpen','allbase'] for t in ['full','net','in']]
  for a,b in pairs:
   if not df[a].notna().any() or not df[b].notna().any():continue
   scale=100 if metric in ('f1','recall','precision','top','auc') else 1
   rows.append(dict(metric=metric,a=a,b=b,**paired((df[a]-df[b])*scale)))
r=pd.DataFrame(rows);r.to_csv(out/'contrasts.csv',index=False)
print(r.query("(metric=='f1' and a=='eq_full') or (metric in ['f1','recall','fpd'] and a=='op_full' and b in ['op_net','fitpen','allpen']) or (metric=='top' and a=='fixed_full' and b=='fixed_net') or (metric=='f1' and a=='eq_net')").round(5).to_string(index=False))
C['same']=abs(C.harm_out-C['empty'])<1e-12
C['zero']=C.harm_out<1e-12
H=C.groupby('kind').agg(count=('i','size'),harm_zero=('zero','mean'),harm_equal_empty=('same','mean'),median_out=('harm_out','median'),median_in=('harm_in','median'),median_net=('net','median'))
print(H);H.to_csv(out/'by_kind.csv')
print('same',C.same.sum(),'zero',C.zero.sum(),'parentless',sum(C.parents==0))
print(D[D.method.isin(['op_net','op_full','eq_full','eq_net','allpen','fitpen','op_in'])].groupby('method')[['tp','fp','indirect','shared_only','other','reverse_path','added','hits']].sum().to_string())
