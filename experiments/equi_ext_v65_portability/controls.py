"""Exploratory post-pilot ablations. Not an implementation of EASE or S3ME."""
from run import *
from scipy.stats import rankdata

def ablate(label,r,X,A):
    u=rankdata(X,axis=0)/(len(X)+1)
    effect=np.zeros_like(A,dtype=float)
    for q in [.90,.95]:
        t=(u>q).astype(float)
        effect+=(t.T@u)/t.sum(0)[:,None]/2
    s=scores(X)
    s['conditional_only']=effect
    s['reverse']=s['directional'].T
    real=label=='Danube'
    mask=np.triu(np.ones_like(A),1) if real else ~np.eye(len(A),dtype=bool)
    return dict(dataset=label,d=len(A),rep=r,**{k:average_precision_score(A[mask],(np.maximum(m,m.T) if real else m)[mask]) for k,m in s.items()})

rows=[ablate(label,r,x,a) for d in (10,30,60) for r in range(4) for label,x,a in simulate(d,r)]
if len(sys.argv)>1: rows.append(ablate('Danube',0,*danube(sys.argv[1])))
df=pd.DataFrame(rows)
df.to_csv('controls.csv',index=False)
print(df.groupby(['dataset','d']).mean().round(4).to_string())
print((df.path>df.directional).groupby(df.d).sum())
