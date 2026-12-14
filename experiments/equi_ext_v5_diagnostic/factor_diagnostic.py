import numpy as np
import csv
from pathlib import Path
D,N,REPS=30,2285,60
tri=np.triu_indices(D,1)
rows=[]
for seed in range(REPS):
    rng=np.random.default_rng(seed+20261202)
    U=rng.standard_t(3,(N,D))/np.sqrt(3)
    F=rng.standard_t(3,N)/np.sqrt(3)
    beta=rng.uniform(.5,1.5,D)
    for c in [0,2,4]:
        R=U+c*F[:,None]*beta[None,:]
        m=R.mean(axis=1); mc=m-m.mean()
        bh=mc@(R-R.mean(axis=0))/(mc@mc)
        V=R-m[:,None]*bh
        for label,X in [('raw',R),('equal_weight_OLS',V),('oracle',U)]:
            Xc=X-X.mean(axis=0)
            cr=(Xc.T@Xc)/np.sqrt(np.outer(np.sum(Xc**2,axis=0),np.sum(Xc**2,axis=0)))
            k=int(.05*N)
            I=np.zeros((N,D),dtype=float)
            np.put_along_axis(I,np.argpartition(X,k-1,axis=0)[:k,:],1,axis=0)
            chi=(I.T@I)/k
            rows.append([seed+20261202,c,label,cr[tri].mean(),chi[tri].mean(),np.max(np.abs(X.sum(axis=1)))])
path=Path(__file__).parent
with open(path/'factor_diagnostic_raw.csv','w') as f:
    w=csv.writer(f);w.writerow(['seed','factor_strength','method','mean_pairwise_pearson','mean_lower_tail_coexceedance','max_abs_row_sum']);w.writerows(rows)
for c in [0,2,4]:
    for label in ['raw','equal_weight_OLS','oracle']:
        a=np.array([r[3:] for r in rows if r[1]==c and r[2]==label]); print(c,label, 'corr %.4f (SE %.4f), tail %.4f (SE %.4f), max row sum %.2g'%(a[:,0].mean(),a[:,0].std(ddof=1)/np.sqrt(REPS),a[:,1].mean(),a[:,1].std(ddof=1)/np.sqrt(REPS),a[:,2].max()))
