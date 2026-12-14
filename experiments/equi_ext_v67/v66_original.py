
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from pathlib import Path
import json
ROOT=Path(__file__).parent
def simulate(d,rep,mech,group,kind,weak=False):
    rng=np.random.default_rng([20261216,group,d,rep,mech])
    p=np.full((d,d), 2/(d-1))
    if kind=="hub":
        hubs=rng.choice(d,max(2,d//10),replace=False)
        p[hubs,:]*=4
    if kind=="layered":
        layer=np.arange(d)*4//d
        p=np.where(layer[:,None]<layer[None,:],4/(d-1),0)
    a=np.triu(rng.random((d,d))<p,1)
    w=a*rng.uniform(.15 if weak else .6,.5 if weak else .9,(d,d))
    x=rng.pareto(2,(600,d))+1
    if rep%2:
        for _ in range(max(1,d//10)):
            ids=rng.choice(d,5,replace=False)
            h=rng.pareto(2,(600,1))+1
            x[:,ids]=np.maximum(x[:,ids],h*rng.uniform(.5,.8,5))
    for j in range(d):
        for i in np.flatnonzero(a[:,j]):
            v=w[i,j]*x[:,i]
            if mech==0: x[:,j]=np.maximum(x[:,j],v)
            else: x[:,j]+=v
    # Source,target, maximum over paths of length >= 2 in DAG.
    closure=w.copy()
    for k in range(d):
        closure=np.maximum(closure,closure[:,k,None]*closure[None,k,:])
    alt=np.max(w[:,:,None]*closure[None,:,:],axis=1)
    truth=a & (w>alt+1e-12) if mech==0 else a
    anc=closure>0
    perm=rng.permutation(d)
    return x[:,perm],truth[perm][:,perm],anc[perm][:,perm],int(a.sum()-truth.sum())
def feature(x):
    n,d=x.shape
    u=rankdata(x,axis=0,method='average')/(n+1)
    cols=[]; gs=[]; os=[]
    for q in (.9,.95):
        t=(u>q).astype(float)
        g=(t.T@u)/t.sum(0)[:,None]
        o=(t.T@t)/np.sqrt(t.sum(0)[:,None]*t.sum(0)[None,:])
        gs.append(g);os.append(o)
        cols.extend([g,g.T,g-g.T,o])
    g=np.mean(gs,axis=0); o=np.mean(os,axis=0)
    corr=np.corrcoef(u,rowvar=False)
    cols.extend([g,g.T,g-g.T,o,corr])
    # Context summaries: intermediary evidence from directional excess above 0.5.
    a=np.maximum(2*g-1,0);np.fill_diagonal(a,0)
    path=np.zeros_like(a); bottleneck=np.zeros_like(a); total=np.zeros_like(a)
    for k in range(d):
        v=a[:,k,None]*a[None,k,:]
        path=np.maximum(path,v);total+=v
        bottleneck=np.maximum(bottleneck,np.minimum(a[:,k,None],a[None,k,:]))
    avg=total/max(d-2,1)
    def broadcast(v,axis):
        return np.broadcast_to(v[:,None] if axis==0 else v[None,:],(d,d))
    context=[path,path.T,bottleneck,bottleneck.T,avg,avg.T,a-path,
        broadcast(a.sum(1)/(d-1),0),broadcast(a.sum(0)/(d-1),1),
        broadcast(a.max(1),0),broadcast(a.max(0),1)]
    return g,np.stack(cols,axis=-1),np.stack(cols+context,axis=-1)
def pack(d,rep,mech,group,kind,weak=False):
    x,y,anc,removed=simulate(d,rep,mech,group,kind,weak)
    g,p,c=feature(x);mask=~np.eye(d,dtype=bool)
    return g[mask],p[mask],c[mask],y[mask],anc[mask],removed
def ap(y,s):
    return average_precision_score(y,s) if y.any() else np.nan
def main():
    train=[pack(d,r,m,0,'ER') for d in (10,20,30) for r in range(12) for m in (0,1)]
    models={}
    for k,j in [('pair',1),('context',2)]:
        x=np.concatenate([a[j] for a in train]);y=np.concatenate([a[3] for a in train])
        for name,model in [('LR',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,C=1))),('HGB',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,l2_regularization=1,random_state=19,early_stopping=False))]:
            model.fit(x,y);models[name+'_'+k]=(model,j)
    records=[]
    for group,(name,d,kind,weak) in enumerate([('ER60',60,'ER',False),('ER100',100,'ER',False),('hub60',60,'hub',False),('layered60',60,'layered',False),('weak60',60,'ER',True)],1):
        for r in range(12):
            for m in (0,1):
                a=pack(d,r,m,group,kind,weak)
                pred={'CTS':a[0],**{k:v[0].predict_proba(a[v[1]])[:,1] for k,v in models.items()}}
                for k,s in pred.items():
                    records.append(dict(group=name,d=d,rep=r,mechanism=['max','additive'][m],latent=r%2,method=k,ap=ap(a[3],s),ancestor_ap=ap(a[4],s),edges=int(a[3].sum()),redundant_removed=a[5]))
    df=pd.DataFrame(records);df.to_csv(ROOT/'per_graph.csv',index=False)
    wide=df.pivot(index=['group','rep','mechanism'],columns='method',values='ap')
    rng=np.random.default_rng(6216);rows=[]
    for group,w in [('ALL',wide)]+list(wide.groupby(level=0)):
        for m in wide.columns:
            z=(w[m]-w.CTS).dropna().values
            ci=np.quantile(z[rng.integers(0,len(z),(3000,len(z)))].mean(1),[.025,.975])
            rows.append(dict(group=group,method=m,ap=w[m].mean(),delta=z.mean(),lo=ci[0],hi=ci[1],n=len(z)))
    pd.DataFrame(rows).to_csv(ROOT/'summary.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
if __name__=='__main__':main()
