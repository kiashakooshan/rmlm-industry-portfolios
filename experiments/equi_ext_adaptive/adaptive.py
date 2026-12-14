from pathlib import Path
import numpy as np,pandas as pd,sys,warnings
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parent; NS=[20261214,88931]
SCENARIOS=['log_max','raw_max','block_missing','additive_MNAR','general_DAG','weak_noisy_missing']
def generate(role,s,r):
    ds=[[12,20,30],[20,35],[31,45,60]][role];d=ds[r%len(ds)];n=([120,200,320] if s==5 else [240,400,600])[r%3]
    st,wr,nr,mr,pr=[np.random.default_rng(NS+[role,s,r,i]) for i in range(5)]
    a=np.zeros((d,d),bool)
    if s==4:a=np.triu(st.random((d,d))<3/(d-1),1)
    else:
        for i in range(d-1):a[i,st.integers(i+1,d)]=True
    w=a*wr.uniform(.08 if s==5 else .35,.5 if s==5 else 1.1,(d,d));x=np.exp(np.clip(nr.gumbel(size=(n,d))/(1.4 if s==1 else 2),-10,10));add=s==3 or (s==4 and r%2==1)
    for j in range(d):
        for i in np.flatnonzero(a[:,j]):
            v=w[i,j]*x[:,i];x[:,j]=x[:,j]+v if add else np.maximum(x[:,j],v)
    truth=a.copy()
    if not add:
        cl=w.copy()
        for k in range(d):cl=np.maximum(cl,cl[:,k,None]*cl[None,k,:])
        truth=a&(w>np.max(w[:,:,None]*cl[None,:,:],axis=1)+1e-12)
    if s!=1:x=np.log(x)
    x=x*nr.uniform(.7,1.4,d)+nr.normal(0,.3,d);x+=nr.normal(0,np.median(np.std(x,axis=0))*(.5 if s==5 else .12),x.shape)
    if s in (2,3,5):
        mask=mr.random(x.shape)<mr.uniform(.03,.28,d)
        if s==2:
            for j in range(d):
                start=mr.integers(n);mask[start:min(start+n//5,n),j]=True
        if s in (3,5):mask|=(x>np.quantile(x,.8,axis=0))&(mr.random(x.shape)<.25)
        x[mask]=np.nan
    p=pr.permutation(d);return x[:,p],truth[p][:,p]
def contexts(a):
    a=a.copy();np.fill_diagonal(a,0);d=len(a);mx=np.zeros_like(a);sm=mx.copy();bn=mx.copy()
    for k in range(d):
        v=a[:,k,None]*a[None,k,:];mx=np.maximum(mx,v);sm+=v;bn=np.maximum(bn,np.minimum(a[:,k,None],a[None,k,:]))
    return [mx,mx.T,a-mx,sm/max(d-2,1),bn,bn.T]
def features(x):
    n,d=x.shape;valid=np.isfinite(x);v=valid.astype(float);count=v.sum(0);pair=v.T@v;u=np.zeros_like(x,float)
    for j in range(d):
        if count[j]:u[valid[:,j],j]=rankdata(x[valid[:,j],j])/(count[j]+1)
    rank=[pair/n,np.broadcast_to(count[:,None]/n,(d,d)),np.broadcast_to(count[None,:]/n,(d,d)),np.full((d,d),np.log(n)),np.full((d,d),np.log(d))];disp=[];ctx=[];gs=[]
    for q in (.8,.9,.95):
        t=((u>q)&valid).astype(float);den=t.T@v;g=(t.T@u+2)/(den+4);o=(t.T@t)/np.maximum(np.sqrt(den*den.T),1);gs.append(g)
        rank.extend([g,g.T,g-g.T,o,den/n,den.T/n]);ctx.extend(contexts(np.maximum(2*g-1,0)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x,axis=0);iqr=np.nanquantile(x,.75,axis=0)-np.nanquantile(x,.25,axis=0);xs=(x-med)/np.where(iqr>1e-10,iqr,1)
        raw=np.zeros((d,d));std=raw.copy();supp=raw.copy();miss=raw.copy()
        for i in range(d):
            rows=valid[:,i]&(x[:,i]>=np.nanquantile(x[:,i],.8));dif=x[rows]-x[rows,i,None];ds=xs[rows]-xs[rows,i,None];ct=np.isfinite(dif).sum(0);supp[i]=ct/max(rows.sum(),1)
            for mat,delta in [(raw,dif),(std,ds)]:
                if len(delta):mat[i]=(np.nanmean(delta,axis=0)-pd.DataFrame(delta).quantile(.05).to_numpy())**2
                else:mat[i]=np.nan
            miss[i]=~np.isfinite(raw[i])|(ct<3)
        qt=-raw/np.maximum(count[None,:],1);scale=np.nanmedian(raw[~np.eye(d,dtype=bool)]);raw=np.log1p(np.maximum(raw,0)/max(scale if np.isfinite(scale) else 1,1e-12));std=np.log1p(np.maximum(std,0))
        for mat in (raw,std):
            rnk=np.full_like(mat,.5)
            for i in range(d):
                ok=np.isfinite(mat[i]);ok[i]=False
                if ok.any():rnk[i,ok]=rankdata(mat[i,ok])/(ok.sum()+1)
            mat=np.where(np.isfinite(mat),mat,0.);disp.extend([mat,mat.T,rnk,rnk.T,rnk-rnk.T]);ctx.extend(contexts(1-rnk))
        disp.extend([supp,supp.T,miss,miss.T])
    return np.mean(gs[1:],axis=0),qt,np.stack(rank,axis=-1),np.stack(rank+disp,axis=-1),np.stack(rank+disp+ctx,axis=-1)
def ap(y,p):return average_precision_score(y,p) if y.any() and np.isfinite(p).all() else np.nan
def fit(train,val,j):
    x=np.concatenate([a[j] for a in train]);y=np.concatenate([a[-1] for a in train]);w=np.concatenate([np.full(len(a[-1]),1/len(a[-1])) for a in train]);w/=w.mean();sc=StandardScaler().fit(x,sample_weight=w);xx=sc.transform(x);opts=[]
    for c in (.1,1,10):
        lr=LogisticRegression(C=c,max_iter=600).fit(xx,y,sample_weight=w);score=np.nanmean([ap(a[-1],lr.predict_proba(sc.transform(a[j]))[:,1]) for a in val]);opts.append((score,c,lr))
    score,c,lr=max(opts,key=lambda a:a[0]);return sc,lr,c,score
def main():
    bench,qroot=map(lambda x:Path(x).resolve(),sys.argv[1:3]);sys.path.insert(0,str(bench));from arborescence import variable_root
    def tree(s):return variable_root(s.T).T
    def pack(role,s,r):
        x,y=generate(role,s,r);f=features(x);m=~np.eye(len(y),dtype=bool);return tuple(a[m] for a in f)+(y[m],)
    train=[pack(0,s,r) for s in range(6) for r in range(8)];print('train ready',flush=True);val=[pack(1,s,r) for s in range(6) for r in range(3)];print('val ready',flush=True)
    methods={'rank_LR':2,'rank_dispersion_LR':3,'full_LR':4};models={k:fit(train,val,j) for k,j in methods.items()};print('selected',[(k,v[2:]) for k,v in models.items()],flush=True)
    np.savez(ROOT/'models.npz',**{k+'_'+a:v for k,(sc,lr,c,score) in models.items() for a,v in [('mean',sc.mean_),('scale',sc.scale_),('coef',lr.coef_),('intercept',lr.intercept_)]});pd.DataFrame([dict(method=k,C=v[2],validation_ap=v[3]) for k,v in models.items()]).to_csv(ROOT/'selection.csv',index=False)
    def scores(x):
        f=features(x);d=x.shape[1];m=~np.eye(d,dtype=bool);out={'CTS_missing':f[0],'QTree_formula':f[1]}
        for k,j in methods.items():
            sc,lr,_,_=models[k];p=np.zeros((d,d));p[m]=lr.predict_proba(sc.transform(f[j][m]))[:,1];out[k]=p
        return out
    def rec(y,out,meta,istree):
        d=len(y);m=~np.eye(d,dtype=bool);i,j=np.triu_indices(d,1);ys=y|y.T;rr=[]
        for k,p in out.items():
            good=np.isfinite(p[m]).all();pred=tree(p) if good and istree else None
            rr.append(dict(**meta,method=k,d=d,ap=ap(y[m],p[m]),skeleton_ap=ap(ys[i,j],np.maximum(p,p.T)[i,j]),tree_f1=2*(pred&y).sum()/(pred.sum()+y.sum()) if pred is not None else np.nan,valid=good,tree_valid=bool(pred.sum()==d-1 and pred.sum(1).max()==1) if pred is not None else None))
        return rr
    dev=[];checks=[]
    for s in range(6):
        for r in range(4):
            x,y=generate(2,s,r);out=scores(x);dev.extend(rec(y,out,dict(scenario=SCENARIOS[s],rep=r,n=len(x)),s!=4))
            if r==0:
                p=np.random.default_rng(NS+[99,s]).permutation(len(y));inv=np.argsort(p);pp=scores(x[:,p]);m=~np.eye(len(y),dtype=bool)
                for k,a in out.items():
                    b=pp[k][inv][:,inv];checks.append(dict(scenario=SCENARIOS[s],method=k,error=np.nanmax(abs(a[m]-b[m])),mask_equal=np.array_equal(np.isfinite(a[m]),np.isfinite(b[m]))))
        print('dev',s,flush=True)
    df=pd.DataFrame(dev);df.to_csv(ROOT/'synthetic_per_graph.csv',index=False);df.groupby('method')[['ap','skeleton_ap','tree_f1']].mean().to_csv(ROOT/'synthetic_summary.csv');df.groupby(['scenario','method'])[['ap','skeleton_ap','tree_f1']].mean().to_csv(ROOT/'synthetic_scenarios.csv');pd.DataFrame(checks).to_csv(ROOT/'checks.csv',index=False)
    w=df.pivot(index=['scenario','rep'],columns='method',values='ap');rng=np.random.default_rng(NS+[98]);rows=[]
    for base in ['rank_LR','rank_dispersion_LR','CTS_missing','QTree_formula']:
        z=(w.full_LR-w[base]).dropna().values;ci=np.quantile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975]);rows.append(dict(baseline=base,delta=z.mean(),lo=ci[0],hi=ci[1],n=len(z)))
    pd.DataFrame(rows).to_csv(ROOT/'paired.csv',index=False);print(df.groupby('method')[['ap','tree_f1']].mean(),flush=True)
    rivers=[]
    for f in sorted((qroot/'qtree/data').glob('*/data.pk')):
        data,labels,y=pd.read_pickle(f);y=np.asarray(y,bool)
        for mode,dd in [('complete',data.dropna()),('available',data)]:rivers.extend(rec(y,scores(dd.to_numpy(float)),dict(river=f.parent.name,mode=mode,n=len(dd)),True))
    dr=pd.DataFrame(rivers);dr.to_csv(ROOT/'river_diagnostics.csv',index=False);dr.groupby(['mode','method'])[['ap','skeleton_ap','tree_f1']].mean().to_csv(ROOT/'river_summary.csv');pd.DataFrame([dict(namespace=str(NS),role=role,scenario=s,rep=r) for role,nr in enumerate([8,3,4]) for s in range(6) for r in range(nr)]).to_csv(ROOT/'root_ledger.csv',index=False);print(dr.groupby(['mode','method'])[['ap','tree_f1']].mean(),flush=True)
if __name__=='__main__':main()
