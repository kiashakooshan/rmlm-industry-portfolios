import numpy as np,pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import v66_original as old
ROOT=Path(__file__).parent
SCENARIOS=['matched','frechet_scale','weak','dense','hidden_additive','mixed_hard']
SLICES={'pair':list(range(13)),'path':list(range(20)),'node':list(range(13))+list(range(20,24)),'full':list(range(24))}
def pack(x,y):
    g,p,c=old.feature(x); mask=~np.eye(len(y),dtype=bool); assert c.shape[-1]==24
    return g[mask],c[mask],y[mask]
def oldpack(d,r,m,group,kind='ER',weak=False):
    x,y,a,_=old.simulate(d,r,m,group,kind,weak); return pack(x,y)
def make(role,s,r,m,d=None):
    d=d or (100 if s==5 else 60); n=300 if s==5 else 600
    st,wr,nr,hr,pr=[np.random.default_rng([67192026,role,s,r,m,i]) for i in range(5)]
    density=(5 if s in (3,5) else 2)/(d-1)
    p=density if s!=5 else np.minimum(density*np.where(np.arange(d)[:,None]%10==0,3.,.8),.9)
    a=np.triu(st.random((d,d))<p,1); lo,hi=(.08,.45) if s in (2,5) else (.6,.9); w=a*wr.uniform(lo,hi,(d,d))
    if s in (1,5):
        alpha=2 if s==1 else nr.uniform(1.4,3.5,d)
        x=(-np.log(nr.uniform(1e-12,1,(n,d))))**(-1/alpha)*np.exp(nr.uniform(-1.5,1.5,d))
    else:x=nr.pareto(2,(n,d))+1
    if s in (4,5) or (s==0 and r%2):
        for _ in range(max(1,d//10)):
            ids=hr.choice(d,5,replace=False); h=(hr.pareto(2,(n,1))+1)*hr.uniform(.5,1.8,5)
            if s in (4,5):x[:,ids]+=h
            else:x[:,ids]=np.maximum(x[:,ids],h)
    for j in range(d):
        for i in np.flatnonzero(a[:,j]):
            v=w[i,j]*x[:,i]
            if m==0:x[:,j]=np.maximum(x[:,j],v)
            else:x[:,j]+=v
    truth=a.copy()
    if m==0:
        for src in range(d):
            best=np.zeros(d)
            for v in range(src+1,d):
                indirect=max((best[k]*w[k,v] for k in range(src+1,v) if a[k,v]),default=0.)
                if a[src,v] and w[src,v]<=indirect+1e-12:truth[src,v]=False
                best[v]=max(w[src,v],indirect)
        cl=w.copy()
        for k in range(d):cl=np.maximum(cl,cl[:,k,None]*cl[None,k,:])
        alt=np.max(w[:,:,None]*cl[None,:,:],axis=1); assert np.array_equal(truth,a&(w>alt+1e-12))
    perm=pr.permutation(d); return x[:,perm],truth[perm][:,perm]
def fit(train,names,shuffle=False):
    x=np.concatenate([a[1] for a in train]); y=np.concatenate([a[2] for a in train])
    if shuffle:
        rng=np.random.default_rng(67193); y=np.concatenate([rng.permutation(a[2]) for a in train])
    return {name:make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,C=1)).fit(x[:,SLICES[name]],y) for name in names}
def evaluate(records,a,models,cohort,s,r,m):
    g,c,y=a; out={'CTS':g,'path_contrast':c[:,19]}
    for prefix,ms in models.items():
        for name,model in ms.items():out[prefix+name]=model.predict_proba(c[:,SLICES[name]])[:,1]
    for name,p in out.items():records.append(dict(cohort=cohort,scenario=s,rep=r,mechanism=['max','additive'][m],method=name,ap=average_precision_score(y,p) if y.any() else np.nan,prevalence=y.mean()))
def main():
    train=[oldpack(d,r,m,0) for d in (10,20,30) for r in range(12) for m in (0,1)]
    historical=fit(train,SLICES); negative=fit(train,['full'],True)
    diverse=[pack(*make(0,s,r,m,d=[10,20,30][r%3])) for s in range(6) for r in range(6) for m in (0,1)]
    mixed=fit(train+diverse,['pair','full']);records=[]
    for group,(name,d,kind,weak) in enumerate([('ER60',60,'ER',False),('ER100',100,'ER',False),('hub60',60,'hub',False),('layered60',60,'layered',False),('weak60',60,'ER',True)],1):
        for r in range(12):
            for m in (0,1):evaluate(records,oldpack(d,r,m,group,kind,weak),{'old_':historical,'shuffled_':negative},'replay',name,r,m)
        print('replay',name,flush=True)
    checks=[]
    for s,name in enumerate(SCENARIOS):
        for r in range(4):
            for m in (0,1):
                x,y=make(1,s,r,m);a=pack(x,y);evaluate(records,a,{'old_':historical,'mixed_':mixed,'shuffled_':negative},'fresh',name,r,m)
                if r==0 and s<4:
                    p=np.random.default_rng([67192026,9,s,m]).permutation(x.shape[1]); inv=np.argsort(p)
                    _,_,c0=old.feature(x);_,_,c1=old.feature(x[:,p]); err=np.max(np.abs(c0-c1[inv][:,inv]));mask=~np.eye(x.shape[1],dtype=bool)
                    model=mixed['full']; a0=model.predict_proba(c0[mask])[:,1];a1=model.predict_proba(c1[inv][:,inv][mask])[:,1]; se=np.max(np.abs(a0-a1))
                    checks.append(dict(scenario=name,mechanism=m,feature_max_error=err,score_max_error=se,passed=err<1e-9 and se<1e-9))
        print('fresh',name,flush=True)
    df=pd.DataFrame(records);df.to_csv(ROOT/'per_graph.csv',index=False);pd.DataFrame(checks).to_csv(ROOT/'checks.csv',index=False)
    wide=df.pivot(index=['cohort','scenario','rep','mechanism'],columns='method',values='ap'); rng=np.random.default_rng(67194);rows=[]
    for cohort,co in wide.groupby(level=0):
        for group,w in [('ALL',co)]+list(co.groupby(level=1)):
            for m in w.columns:
                z=(w[m]-w.CTS).dropna().values
                if not len(z):continue
                ci=np.quantile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975]);rows.append(dict(cohort=cohort,scenario=group,method=m,ap=w[m].mean(),delta=z.mean(),lo=ci[0],hi=ci[1],n=len(z)))
    pd.DataFrame(rows).to_csv(ROOT/'summary.csv',index=False);print(pd.DataFrame(rows).query('scenario=="ALL"').round(4).to_string(index=False))
if __name__=='__main__':main()
