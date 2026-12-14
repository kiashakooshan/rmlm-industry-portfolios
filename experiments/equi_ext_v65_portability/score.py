"""Upper-tail scores, [source,target]. No labels, fit or node IDs."""
import numpy as np
from scipy.stats import rankdata

def scores(X):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<100 or X.shape[1]<2 or not np.isfinite(X).all() or (np.ptp(X,axis=0)==0).any():
        raise ValueError('Need >=100 complete rows, >=2 nonconstant columns')
    n,d=X.shape
    u=rankdata(X,axis=0,method='average')/(n+1)
    co=np.zeros((d,d)); direction=np.zeros_like(co)
    for q in (.90,.95):
        t=(u>q).astype(float)
        m=t.sum(0)
        if (m<3).any(): raise ValueError('Insufficient tail support')
        overlap=(t.T@t)/np.sqrt(m[:,None]*m[None,:])
        effect=(t.T@u)/m[:,None]
        co+=overlap/2
        direction+=overlap*(1+effect-effect.T)/2
    for a in (co,direction): np.fill_diagonal(a,0)
    via=np.zeros_like(co)
    for k in range(d):
        via=np.maximum(via,direction[:,k,None]*direction[None,k,:])
    adjusted=direction-via
    np.fill_diagonal(adjusted,0)
    return dict(overlap=co,directional=direction,path=adjusted)
