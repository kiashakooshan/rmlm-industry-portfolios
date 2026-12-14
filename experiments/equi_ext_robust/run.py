from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import stress_generator as sim
import v66_original as old
ROOT=Path(__file__).parent; NS=68192026
NAMES=sim.SCENARIOS+['short','nonlinear']

def features(x):
    g,_,base=old.feature(x); n,d=x.shape
    u=rankdata(x,axis=0,method='average')/(n+1); extra=[]; cond=[]
    for q in (.8,min(.975,1-15/(n+1))):
        t=(u>q).astype(float); count=t.sum(0); z=(t.T@u)/np.maximum(count[:,None],1)
        o=(t.T@t)/np.maximum(np.sqrt(count[:,None]*count[None,:]),1)
        a=np.maximum(2*z-1,0);np.fill_diagonal(a,0);mx=np.zeros_like(a);sm=np.zeros_like(a)
        for k in range(d):
            v=a[:,k,None]*a[None,k,:];mx=np.maximum(mx,v);sm+=v
        extra.extend([z,z.T,z-z.T,o,mx,mx.T,a-mx,sm/max(d-2,1)])
    extra.extend([np.full_like(g,np.log(n)),np.full_like(g,np.log(d))])
    for q in (.8,.9):
        t=u>q; z=(t.astype(float).T@u)/np.maximum(t.sum(0)[:,None],1)
        a=np.maximum(2*z-1,0);np.fill_diagonal(a,0)
        cm=np.zeros((d,d)); supp=cm.copy(); drop=cm.copy()
        for i in range(d):
            rows=t[:,i]; non=(~t[rows]).astype(float); count=non.sum(0)
            conditional=(non.T@u[rows]+8*z[i][None,:])/(count[:,None]+8)
            weights=(a[i,:,None]*a)**4;weights[i,:]=0;np.fill_diagonal(weights,0)
            den=weights.sum(0); safe=np.maximum(den,1e-15)
            cm[i]=np.where(den>1e-15,(weights*conditional).sum(0)/safe,z[i])
            supp[i]=(weights*(count[:,None]/max(rows.sum(),1))).sum(0)/safe
            drop[i]=(weights*np.maximum(z[i][None,:]-conditional,0)).sum(0)/safe
        cond.extend([cm,cm.T,supp,supp.T,drop,drop.T])
    return g,np.concatenate([base,np.stack(extra,axis=-1),np.stack(cond,axis=-1)],axis=-1)

def pack(role,s,r,m):
    d=[10,20,30,40][r%4] if role==0 else [30,50][r%2] if role==1 else [60,100][r%2]
    x,y=sim.make(role,s,r,m,d);g,f=features(x);mask=~np.eye(d,dtype=bool)
    return dict(role=role,s=s,r=r,m=m,d=d,n=len(x),g=g[mask],f=f[mask],y=y[mask])
def weights(gs):
    w=np.concatenate([np.full(len(a['y']),1/len(a['y'])) for a in gs]);return w/w.mean()
def ap(y,p):return average_precision_score(y,p) if y.any() else np.nan
def f1(y,p):return 2*np.sum(y&p)/max(y.sum()+p.sum(),1)
def ece(y,p):
    ix=np.minimum((p*10).astype(int),9);return sum(abs(p[ix==b].sum()-y[ix==b].sum()) for b in range(10))/len(y)
def ll(y,p):
    p=np.clip(p,1e-9,1-1e-9);return -np.mean(y*np.log(p)+(~y)*np.log1p(-p))
def logits(p):return logit(np.clip(p,1e-8,1-1e-8))[:,None]
def main():
    sets={}
    for role,nr in enumerate([6,2,2,4]):
        sets[role]=[pack(role,s,r,m) for s in range(8) for r in range(nr) for m in (0,1)]
        print('packed',role,len(sets[role]),flush=True)
    train,val,cal,dev=[sets[i] for i in range(4)]; x=np.concatenate([a['f'] for a in train]);y=np.concatenate([a['y'] for a in train]); w=weights(train)
    slices={'legacy_context':slice(0,24),'multiscale':slice(0,42),'conditional_context':slice(0,54)}
    models={}; selection=[]; calibrators={}; thresholds={}; records=[]; risk=[];checks=[]
    cy=np.concatenate([a['y'] for a in cal]);cw=weights(cal)
    for name,sl in slices.items():
        sc=StandardScaler().fit(x[:,sl],sample_weight=w);xx=sc.transform(x[:,sl]);candidates=[]
        for C in (.1,1,10):
            lr=LogisticRegression(max_iter=500,C=C).fit(xx,y,sample_weight=w)
            vv=[lr.predict_proba(sc.transform(a['f'][:,sl]))[:,1] for a in val]; score=np.nanmean([ap(a['y'],p) for a,p in zip(val,vv)]);selection.append(dict(method=name,C=C,validation_ap=score,iterations=lr.n_iter_[0]));candidates.append((score,C,lr,vv))
        score,C,lr,vv=max(candidates,key=lambda a:a[0]);models[name]=(sc,lr,sl)
        thresholds[name]=float(max(np.geomspace(.005,.95,100),key=lambda t:np.mean([f1(a['y'],p>=t) for a,p in zip(val,vv)])))
        cp=np.concatenate([lr.predict_proba(sc.transform(a['f'][:,sl]))[:,1] for a in cal]);calibrators[name]=LogisticRegression(C=1000,max_iter=500).fit(logits(cp),cy,sample_weight=cw)
        print('selected',name,C,score,thresholds[name],flush=True)
    cp=np.concatenate([a['g'] for a in cal]);calibrators['CTS']=LogisticRegression(C=1000,max_iter=500).fit(logits(cp),cy,sample_weight=cw)
    thresholds['CTS']=float(max(np.linspace(.5,.99,100),key=lambda t:np.mean([f1(a['y'],a['g']>=t) for a in val])))
    for a in dev:
        y=a['y'];scores={'CTS':a['g']};scores.update({k:lr.predict_proba(sc.transform(a['f'][:,sl]))[:,1] for k,(sc,lr,sl) in models.items()})
        for name,p in scores.items():
            pc=calibrators[name].predict_proba(logits(p))[:,1];pred=p>=thresholds[name]
            meta=dict(scenario=NAMES[a['s']],rep=a['r'],mech=a['m'],d=a['d'],n=a['n'],method=name)
            records.append(dict(**meta,ap=ap(y,p),ap_cal=ap(y,pc),f1=f1(y,pred),brier=np.mean((p-y)**2),brier_cal=np.mean((pc-y)**2),ece=ece(y,p),ece_cal=ece(y,pc),logloss=ll(y,p),logloss_cal=ll(y,pc),prevalence=y.mean()))
            for t in (.2,.5,.8):
                accept=pc>=t;risk.append(dict(**meta,threshold=t,selected=int(accept.sum()),true_positive=int((accept&y).sum()),positives=int(y.sum()),pairs=len(y)))
        if a['r']==0:
            x0,_=sim.make(3,a['s'],a['r'],a['m'],a['d']); perm=np.random.default_rng([NS,9,a['s'],a['m']]).permutation(a['d']);inv=np.argsort(perm);_,f0=features(x0);_,fp=features(x0[:,perm]);fp=fp[inv][:,inv];mask=~np.eye(a['d'],dtype=bool);err=np.max(abs(f0-fp));se=max(np.max(abs(lr.predict_proba(sc.transform(f0[mask][:,sl]))-lr.predict_proba(sc.transform(fp[mask][:,sl])))) for sc,lr,sl in models.values());checks.append(dict(scenario=NAMES[a['s']],mech=a['m'],feature_error=err,score_error=se,passed=err<1e-9 and se<1e-9))
    df=pd.DataFrame(records);df.to_csv(ROOT/'per_graph.csv',index=False);pd.DataFrame(selection).to_csv(ROOT/'selection.csv',index=False);pd.DataFrame(checks).to_csv(ROOT/'checks.csv',index=False);pd.DataFrame(risk).to_csv(ROOT/'positive_selection.csv',index=False)
    summary=df.groupby('method').mean(numeric_only=True).reset_index();summary.to_csv(ROOT/'summary.csv',index=False)
    df.groupby(['scenario','method']).mean(numeric_only=True).reset_index().to_csv(ROOT/'scenarios.csv',index=False)
    wide=df.pivot(index=['scenario','rep','mech'],columns='method',values='ap'); rng=np.random.default_rng([NS,10]);rows=[]
    for group,ww in [('ALL',wide)]+list(wide.groupby(level=0)):
        for a,b in [('conditional_context','legacy_context'),('multiscale','legacy_context'),('conditional_context','multiscale'),('conditional_context','CTS'),('legacy_context','CTS')]:
            z=(ww[a]-ww[b]).dropna().values;ci=np.quantile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975]);rows.append(dict(scenario=group,method=a,baseline=b,delta=z.mean(),lo=ci[0],hi=ci[1],n=len(z)))
    pd.DataFrame(rows).to_csv(ROOT/'paired.csv',index=False)
    pd.DataFrame([dict(method=k,threshold=thresholds[k],cal_slope=pl.coef_[0,0],cal_intercept=pl.intercept_[0]) for k,pl in calibrators.items()]).to_csv(ROOT/'calibration.csv',index=False)
    pd.DataFrame([dict(role=a['role'],scenario=NAMES[a['s']],rep=a['r'],mechanism=a['m'],d=a['d'],n=a['n'],namespace=NS) for gs in sets.values() for a in gs]).to_csv(ROOT/'root_ledger.csv',index=False)
    print(summary[['method','ap','f1','brier','brier_cal','ece','ece_cal']].to_string(index=False),flush=True);print(pd.DataFrame(rows).query('scenario=="ALL"').to_string(index=False),flush=True)
if __name__=='__main__':main()
