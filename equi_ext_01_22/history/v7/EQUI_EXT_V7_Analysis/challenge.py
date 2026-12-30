"""Reproduce the historical contrasts from evaluator tables, without private labels."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
x=pd.read_csv(out/'source/per_graph.csv')
assert len(x)==756 and not x.duplicated(['id','method']).any()
assert x.id.nunique()==108 and x.acyclic.all() and not x.failure.any()
assert np.allclose(2*x.tp/(x.truth+x.estimated),x.directed_f1)
x['ceiling']=2*x.screen_hits/(x.truth+x.screen_hits)
x.groupby('method')[['directed_f1','screen_recall','ceiling','precision','recall','shd']].mean().to_csv(out/'challenge_methods.csv')
y=x[x.method.isin(['learned_decoder','cts_decoder'])]
a=y[y.method.eq('learned_decoder')].set_index('id').sort_index()
b=y[y.method.eq('cts_decoder')].set_index('id').sort_index()
assert len(a)==108 and a.index.equals(b.index)
assert (a[['scenario','d','m','rep']]==b[['scenario','d','m','rep']]).all().all()
clean=a.scenario.isin(['reference','small','weak'])
assert clean.sum()==54
rows=[]
for group,subset,metrics in [('all',a.d>0,['directed_f1','screen_recall','ceiling']),('clean',clean,['minimal_f1','directed_f1'])]:
    for density in [0,1,4]:
        idx=subset & ((density==0)|(a.m==density))
        for metric in metrics:
            u,v=a.loc[idx,metric],b.loc[idx,metric]
            assert u.notna().all() and v.notna().all()
            delta=u-v
            rows.append(dict(group=group,m=density or 'both',metric=metric,graphs=len(delta),learned=u.mean(),cts=v.mean(),difference=delta.mean(),wins=(delta>1e-12).sum(),ties=(delta.abs()<=1e-12).sum(),losses=(delta< -1e-12).sum()))
t=pd.DataFrame(rows)
t.to_csv(out/'challenge_contrasts.csv',index=False)
print(t.to_string(index=False))
extra=b.candidates-a.candidates
assert extra.min()>=0 and int(extra.sum())==195 and (extra>0).sum()==51
z=pd.read_csv(out/'source/exclusive_bounds.csv').set_index('id').sort_index()
assert z.index.equals(a.index) and (z.tp_gain==a.tp-b.tp).all()
# Bound true positives outside the other mask with the FP counts first.
lo=(z.learned_outside-a.fp).clip(lower=0)-np.minimum(z.cts_outside,b.tp)
hi=np.minimum(z.learned_outside,a.tp)-(z.cts_outside-b.fp).clip(lower=0)
# Identical shared directed predictions cancel. Intersect the two constraints.
lower=np.maximum(lo,z.tp_gain-z.learned_shared_unique)
upper=np.minimum(hi,z.tp_gain+z.cts_shared_unique)
assert (lower==z.joint_lo).all() and (upper==z.joint_hi).all()
assert z.tp_gain.sum()==2010 and lower.sum()==1929 and upper.sum()==2126
print('Excess CTS pairs',extra.sum(),'net TP',z.tp_gain.sum(),'lower bound on net exclusive TP',lower.sum())
