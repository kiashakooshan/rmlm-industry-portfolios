"""Independent algorithm implementations, NOT authors' packages."""
from pathlib import Path
import sys,time
import numpy as np,pandas as pd,networkx as nx
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(sys.argv[1] if len(sys.argv)>1 else ROOT.parent/'equi_ext_robust').resolve()))
import run as rb
import stress_generator as sim
NS=2026121409

def gamma(x,k):
    n,d=x.shape;u=rankdata(x,axis=0,method='average')/(n+1)
    t=(u>=np.sort(u,axis=0)[-k,:]).astype(float)
    return t.T@u/t.sum(0)[:,None]
def ease_order(g):
    g=g.copy();np.fill_diagonal(g,-np.inf);remain=list(range(len(g)));out=[]
    while remain:
        scores=g[np.ix_(remain,remain)].max(0);out.append(remain.pop(int(np.argmin(scores))))
    return np.argsort(out)
def forward(order):return order[:,None]<order[None,:]
def ap(y,s):return average_precision_score(y,s) if y.any() else np.nan
from arborescence import variable_root as tree
def qtree_scores(x):
    d=x.shape[1];s=np.zeros((d,d))
    for i in range(d):
        a=x-x[:,i,None];s[i]=-(a.mean(0)-np.quantile(a,.05,axis=0))**2
    return s
def make_tree(d,rep,regime):
    rng=np.random.default_rng([NS,d,rep,regime]);n=428 if d==31 else 600
    und=nx.from_prufer_sequence(rng.integers(0,d,size=d-2).tolist());root=int(rng.integers(d));edges=list(nx.bfs_edges(und,root));y=np.zeros((d,d),bool);x=rng.gumbel(size=(n,d))
    if regime==2:
        ids=rng.choice(d,d//2,replace=False);x[:,ids]=rng.normal(size=(n,len(ids)))
    for i,j in edges:
        y[i,j]=1;w=rng.uniform(np.log(.1),np.log(.3 if regime==1 else 1.));x[:,j]=np.maximum(x[:,j],x[:,i]+w)
    x+=rng.normal(0,.3*np.median(x.std(0,ddof=1)),size=x.shape);p=rng.permutation(d)
    return x[:,p],y[p][:,p]
def fit():
    train=[rb.pack(0,s,r,m) for s in range(8) for r in range(6) for m in (0,1)]
    x=np.concatenate([a['f'] for a in train]);y=np.concatenate([a['y'] for a in train]);w=rb.weights(train)
    sc=StandardScaler().fit(x,sample_weight=w);lr=LogisticRegression(max_iter=500,C=10).fit(sc.transform(x),y,sample_weight=w)
    assert lr.n_iter_[0]<500
    def score(x):
        g,f=rb.features(x);mask=~np.eye(len(g),dtype=bool);p=np.zeros_like(g);p[mask]=lr.predict_proba(sc.transform(f[mask]))[:,1];return g,p
    np.savez(ROOT/'frozen_lr.npz',mean=sc.mean_,scale=sc.scale_,coef=lr.coef_,intercept=lr.intercept_)
    return score
def eval_general(score):
    rec=[]
    for s in range(8):
      for r in range(4):
       for m in (0,1):
        d=[60,100][r%2];x,y=sim.make(3,s,r,m,d);mask=~np.eye(d,dtype=bool);g,p=score(x);n=len(x);row=dict(scenario=rb.NAMES[s],rep=r,mechanism=m,d=d,n=n);scores={'CTS':g,'context':p};orders={'context_score_order':ease_order(p)}
        for name,k in [('EASE_default',int(n**.4)),('EASE_5pct',int(n*.05))]:
            order=ease_order(gamma(x,k));orders[name]=order;scores[name+'_CTS_adapter']=np.where(forward(order),g,0)
        for name,order in orders.items():rec.append(dict(**row,method=name,metric='backward_edge_fraction',value=(y&~forward(order)).sum()/y.sum()))
        for name,v in scores.items():rec.append(dict(**row,method=name,metric='direct_AP',value=ap(y[mask],v[mask])))
        i,j=np.triu_indices(d,1);u=rankdata(x,axis=0);c=np.corrcoef(u,rowvar=False);t=(u/(n+1)>.9).astype(float);o=t.T@t/np.sqrt(t.sum(0)[:,None]*t.sum(0)[None,:]);ys=(y|y.T)[i,j]
        for name,v in [('CTS',g),('context',p),('Spearman',abs(c)),('tail_overlap',o)]:rec.append(dict(**row,method=name,metric='skeleton_AP',value=ap(ys,np.maximum(v,v.T)[i,j])))
    return pd.DataFrame(rec)
def eval_trees(score):
    rec=[]
    for d in (31,60):
      for regime in range(3):
       for r in range(6):
        x,y=make_tree(d,r,regime);g,p=score(x);q=qtree_scores(x);c=abs(np.corrcoef(rankdata(x,axis=0),rowvar=False));mask=~np.eye(d,dtype=bool);i,j=np.triu_indices(d,1)
        for name,s in [('QTree_fixed_reimplementation',q),('CTS',g),('context',p),('Spearman',c)]:
            t=tree(s);rec.append(dict(d=d,regime=['standard','weak','mixed'][regime],rep=r,n=len(x),method=name,ap=ap(y[mask],s[mask]),tree_f1=(t&y).sum()/(d-1),skeleton_f1=((t|t.T)&(y|y.T))[i,j].sum()/(d-1),root_correct=int(np.array_equal(t.sum(0)==0,y.sum(0)==0))))
        print('tree',d,regime,r,flush=True)
    return pd.DataFrame(rec)
def main():
    t=time.time();score=fit();print('fit complete',time.time()-t,flush=True)
    general=eval_general(score);general.to_csv(ROOT/'general_per_graph.csv',index=False);gs=general.groupby(['metric','method']).value.agg(['mean','count']).reset_index();gs.to_csv(ROOT/'general_summary.csv',index=False);print(gs.to_string(index=False),flush=True)
    trees=eval_trees(score);trees.to_csv(ROOT/'tree_per_graph.csv',index=False);ts=trees.groupby('method')[['ap','tree_f1','skeleton_f1','root_correct']].mean();ts.to_csv(ROOT/'tree_summary.csv');trees.groupby(['regime','method'])[['ap','tree_f1','skeleton_f1','root_correct']].mean().to_csv(ROOT/'tree_scenarios.csv');print(ts.to_string(),flush=True)
    rng=np.random.default_rng(NS);rows=[]
    for group,df in [('all',trees)]+list(trees.groupby('regime')):
        for met in ['ap','tree_f1','skeleton_f1']:
            w=df.pivot(index=['d','regime','rep'],columns='method',values=met)
            for other in ['QTree_fixed_reimplementation','CTS']:
                z=(w.context-w[other]).values;ci=np.quantile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975]);rows.append(dict(group=group,metric=met,comparison='context-minus-'+other,delta=z.mean(),lo=ci[0],hi=ci[1],n=len(z)))
    pd.DataFrame(rows).to_csv(ROOT/'tree_paired.csv',index=False);print('seconds',time.time()-t,flush=True)
if __name__=='__main__':main()
