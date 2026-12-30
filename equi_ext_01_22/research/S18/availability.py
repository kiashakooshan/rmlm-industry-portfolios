"""Exploratory audit of existing scores with no retraining and no threshold choice."""
from experiment import *
import pandas as pd
def audit():
 C=pd.read_csv(out/'destinations.csv')
 O=pd.read_csv(out/'options.csv').groupby(['id','j'])[['static','hard','adaptive']].max()
 pred=fit(cache(0));rows=[]
 for q in cache(1):
  a=first(q,pred);gid=q['meta']['id'];T=q['T'];A=a['A']
  B=T&~A;M=B&q['mask'];L=M&~reach(A).T&(A.sum(0)<10)[None,:]
  for x in C[C.id==gid].itertuples():
   j=x.j
   if x.positives:cls='available'
   elif not B[:,j].any():cls='complete'
   elif not M[:,j].any():cls='outside'
   elif not L[:,j].any():cls='blocked'
   else:cls='gain_filter'
   rows.append(dict(id=gid,j=j,status=cls,first_true=x.first_true,**O.loc[gid,j].to_dict()))
 R=pd.DataFrame(rows);R.to_csv(out/'availability.csv',index=False)
 print(R.groupby('status').adaptive.agg(['size','median','mean']).to_string())
 for pos,neg in [('available',['complete','outside','blocked','gain_filter']),('outside',['complete'])]:
  vals=[]
  for gid,G in R.groupby('id'):
   aa=G[G.status==pos];bb=G[G.status.isin(neg)]
   if len(aa)*len(bb)==0:continue
   v={}
   for t in ['static','hard','adaptive']:
    diff=aa[t].to_numpy()[:,None]-bb[t].to_numpy()[None,:]
    v[t]=np.mean((diff>0)+.5*(diff==0))
   vals.append(v)
  print(pos,neg,len(vals),pd.DataFrame(vals).mean())
if __name__=='__main__':audit()
