"""Post-hoc decomposition only. Use simulation truth after freezing all decisions."""
from experiment import *
import pandas as pd
def diagnostic():
 pred=fit(cache(0));DD=pd.read_csv(out/'second.csv');R=pd.read_csv(out/'feasible.csv').set_index(['id','j'])
 records=[]
 for q in cache(1):
  a=first(q,pred);T=q['T'];A=a['A'];gid=q['meta']['id']
  B=T&~A;M=B&q['mask'];L=M&~reach(A).T&(A.sum(0)<10)[None,:]
  for x in DD[DD.id==gid].itertuples():
   j=x.j
   if x.hit:continue
   row=R.loc[gid,j]
   if not B[:,j].any():reason='no_missing'
   elif not M[:,j].any():reason='outside_mask'
   elif not L[:,j].any():reason='blocked'
   elif not row.any_true:reason='gain_filter'
   elif not row.reachable:reason='dominated'
   elif not row.upper_half:reason='below_half_only'
   else:reason='within_half'
   assert row.any_true==(reason in ['dominated','below_half_only','within_half'])
   records.append(dict(id=gid,method=x.method,j=j,i=x.i,first_true=x.first_true,reason=reason))
 F=pd.DataFrame(records);F.to_csv(out/'false_second.csv',index=False)
 print(pd.crosstab(F.method,F.reason).to_string())
if __name__=='__main__':diagnostic()
