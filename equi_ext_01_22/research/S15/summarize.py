from pathlib import Path
import numpy as np,pandas as pd,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun')
df=pd.read_csv(out/'per_graph.csv')
g=pd.read_csv(out/'ledger.csv');print(g.groupby('split')[['candidates','positives','tie','half_tie']].sum())
print(df.query("arm=='context'").mixed.describe(),df.query("arm=='context'").mixed.sum())
def calc(by,name):
 a=df.groupby(by).agg(eligible=('top','count'),graphs=('id','count'),top=('top','mean'),auc=('auc','mean'),f1=('f1','mean'),precision=('precision','mean'),recall=('recall','mean'),added=('added','sum'),added_true=('added_true','sum'),coverage=('added',lambda v:(v>0).mean()))
 a.to_csv(out/(name+'.csv'));return a
s=calc(['arm'],'macro_unweighted');print(s.round(5).to_string())
c=calc(['d','n','m','arm'],'cells')
w=c.groupby('arm').mean()
w[['top','auc','f1','precision','recall','coverage']].to_csv(out/'balanced.csv')
print(w[['top','auc','f1','precision','recall','coverage']].round(5).to_string())
print(c.loc[c.index.get_level_values('arm')=='context'][['eligible','top','f1']])
rows=[]
for key in ('top','auc','f1','precision','recall'):
 tab=df.pivot(index=['d','n','m','rep'],columns='arm',values=key).dropna(axis=1,how='all').dropna()
 for a,b in [('context',b) for b in tab.columns if b!='context']+[('strong','base'),('context','raw44'),('half','base')]:
  if b not in tab or a not in tab or (a=='context' and b=='raw44' and any(r['metric']==key and r['reference']==b for r in rows)):continue
  rng=np.random.default_rng(152061)
  t=100*(tab[a]-tab[b]);draw=[];means=[]
  for _,v in t.groupby(level=[0,1,2]):
   h=v.to_numpy()
   draw.append(rng.choice(h,(5000,len(h))).mean(1));means.append(h.mean())
  assert len(draw)==8
  low,high=np.quantile(np.mean(draw,0),[.025,.975])
  rows.append(dict(metric=key,method=a,reference=b,N=len(t),win=(t>1e-10).sum(),tie=(abs(t)<=1e-10).sum(),loss=(t< -1e-10).sum(),pp=np.mean(means),lo=low,hi=high))
b=pd.DataFrame(rows)
b.to_csv(out/'contrasts.csv',index=False)
print(b[b.metric.isin(['top','f1'])].round(4).to_string(index=False))
print(c.xs('context',level=3)[['f1','top','auc']]-c.xs('strong',level=3)[['f1','top','auc']])
