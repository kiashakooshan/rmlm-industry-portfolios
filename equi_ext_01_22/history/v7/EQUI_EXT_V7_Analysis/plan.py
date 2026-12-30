"""Planning and proposed primary analysis only. Does not read future outcomes."""
from itertools import product
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm,t
out=Path(__file__).parent
keys=['scenario','d','m']
levels=list(product(['reference','small','weak'],[20,50,100],[1,4]))
def summarize(frame):
    required={'id','learned','cts',*keys}
    if not required<=set(frame) or frame.id.isna().any() or not frame.id.is_unique: raise ValueError('IDs or columns')
    if not frame[['learned','cts']].apply(lambda x:x.between(0,1)).all().all():raise ValueError('score outside [0,1]')
    g=frame.assign(delta=frame.learned-frame.cts).groupby(keys).delta.agg(['mean','var','size'])
    if len(frame)!=144 or set(g.index)!=set(levels) or not g['size'].eq(8).all():raise ValueError('incomplete design')
    v=g['var']/(8*18**2)
    if v.sum()==0:raise ValueError('zero variance, report only descriptive estimate')
    df=v.sum()**2/((v**2).sum()/7)
    half=t.ppf(.975,df)*np.sqrt(v.sum())
    est=g['mean'].mean()
    return dict(mean=est,lo=est-half,hi=est+half,df=df,positive=bool(est-half>0),above_two_points=bool(est-half>.02))
if __name__=='__main__':
    rows=[]
    for sd in [.04,.06,.08,.10,.12]:
        lam=.02*np.sqrt(144)/sd
        rows.append(dict(assumed_sd=sd,true_gap=.02,planned_N=144,normal_power=norm.cdf(lam-norm.ppf(.975))+norm.cdf(-lam-norm.ppf(.975))))
    pd.DataFrame(rows).to_csv(out/'planning_sensitivity.csv',index=False)
    cells=[]
    for scenario,d,m in levels:
        cells.append(dict(scenario=scenario,d=d,m=m,n={'reference':240,'small':3*d//4,'weak':180}[scenario],replicates=8))
    pd.DataFrame(cells).to_csv(out/'proposed_cells.csv',index=False)
    # Artificial calculation tests. No graphs, inputs or final-test seeds are generated.
    example=pd.DataFrame([(*cell,i,.50+.01*(i%8),.50) for i,cell in enumerate(c for c in levels for _ in range(8))],columns=keys+['id','learned','cts'])
    assert np.isclose(summarize(example)['mean'],.035)
    for bad in (example.iloc[:-1],example.assign(id=0),example.assign(learned=np.nan)):
        try:summarize(bad)
        except ValueError:continue
        raise AssertionError('invalid data accepted')
    print('Passed design, duplicate, missing and invalid score tests.')
