from pathlib import Path
import sys,hashlib,traceback
import numpy as np,pandas as pd,networkx as nx
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
ROOT=Path(__file__).resolve().parent
qroot,robust,bench=map(lambda x:Path(x).resolve(),sys.argv[1:4])
sys.path.insert(0,str(robust));import run as rb
sys.path.insert(0,str(bench));from arborescence import variable_root
sys.path.insert(0,str(qroot/'qtree'));from QTree import QTree,quantileDispersion
frozen=np.load(bench/'frozen_lr.npz')
def learned(x):
    with np.errstate(invalid='ignore',divide='ignore'):g,f=rb.features(x)
    m=~np.eye(len(g),dtype=bool)
    if not np.isfinite(f[m]).all():raise ValueError('nonfinite features')
    return g,expit(((f-frozen['mean'])/frozen['scale'])@frozen['coef'].ravel()+frozen['intercept'][0])
def tree(s):return variable_root(s.T).T
def closure(y):
    z=y.copy()
    for k in range(len(z)):z|=z[:,k,None]&z[None,k,:]
    return z
def f1(a,b):return 2*(a&b).sum()/(a.sum()+b.sum())
def record(river,mode,name,y,s,t,q=None,var=None):
    d=len(y);m=~np.eye(d,dtype=bool);i,j=np.triu_indices(d,1);ys=y|y.T
    ok=np.isfinite(s[m]).all()
    valid=bool(t.sum()==d-1 and nx.is_arborescence(nx.DiGraph(t.T)) and t.sum(1).max()==1)
    return dict(river=river,mode=mode,method=name,q=q,variability=var,d=d,direct_ap=ap(y[m],s[m]) if ok else np.nan,skeleton_ap=ap(ys[i,j],np.maximum(s,s.T)[i,j]) if ok else np.nan,direct_f1=f1(y,t),skeleton_f1=f1(ys,t|t.T),ancestor_f1=f1(closure(y),closure(t)),root_correct=int(np.array_equal(y.sum(1)==0,t.sum(1)==0)),tree_valid=valid,edges=int(t.sum()))
def official(df,river,mode,y):
    d=len(y);t=QTree(smallR=.05,q=.8,weights='nan').fit(df).astype(bool)
    w=df.shape[0]-df.isna().sum();s=-np.stack([quantileDispersion(i,df,.05,.8,w) for i in range(d)])
    return record(river,mode,'QTree_official_fixed',y,s,t,.8)
def main():
    records=[];meta=[];checks=[];fail=[]
    for f in sorted((qroot/'qtree/data').glob('*/data.pk')):
        river=f.parent.name;df,labels,y=pd.read_pickle(f);y=np.asarray(y,bool);cc=df.dropna();d=len(y)
        assert list(df.columns)==list(range(d)) and y.sum()==d-1 and y.sum(1).max()==1
        meta.append(dict(river=river,n_raw=len(df),n_complete=len(cc),d=d,missing_fraction=df.isna().to_numpy().mean(),min_station_n=int(df.notna().sum().min()),data_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        x=cc.to_numpy();n=len(x)
        try:
            g,p=learned(x);u=rankdata(x,axis=0)/(n+1);t=(u>.9).astype(float);o=t.T@t/np.maximum(np.sqrt(t.sum(0)[:,None]*t.sum(0)[None,:]),1);c=abs(np.corrcoef(u,rowvar=False))
            for name,s in [('EQUI_EXT_frozen',p),('CTS',g),('Spearman',c),('tail_overlap',o)]:records.append(record(river,'complete',name,y,s,tree(s)))
            for k in range(3):
                perm=np.random.default_rng([20261214,d,k]).permutation(d);inv=np.argsort(perm);gp,pp=learned(x[:,perm]);err=np.max(abs(p-pp[inv][:,inv]));checks.append(dict(river=river,rep=k,score_error=err,tree_agrees=bool(np.array_equal(tree(p),tree(pp)[inv][:,inv]))))
        except Exception as e:fail.append(dict(river=river,mode='complete',method='context_family',error=repr(e)));traceback.print_exc()
        for mode,dd in [('complete',cc),('original',df)]:
            if mode=='original' and len(cc)==len(df):continue
            try:records.append(official(dd,river,mode,y))
            except Exception as e:fail.append(dict(river=river,mode=mode,method='official',error=repr(e)));traceback.print_exc()
    pd.DataFrame(records).to_csv(ROOT/'river_results.csv',index=False);pd.DataFrame(meta).to_csv(ROOT/'data_inventory.csv',index=False);pd.DataFrame(checks).to_csv(ROOT/'permutation.csv',index=False);pd.DataFrame(fail,columns=['river','mode','method','error']).to_csv(ROOT/'failures.csv',index=False)
    print(pd.DataFrame(records).to_string(index=False),flush=True)
if __name__=='__main__':main()
