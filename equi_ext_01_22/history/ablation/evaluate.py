"""Read only precomputed screening scores and public development minimum labels."""
from pathlib import Path
import sys,hashlib,zipfile,io
import numpy as np,pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
if not __debug__:raise RuntimeError("asserts required")
def archive(path,digest):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
 return zipfile.ZipFile(path)
B=archive(sys.argv[1],'67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe')
Z=archive(sys.argv[2],'581b1226775d1c4e3e525df8e43b30d2e469f56aa3be1acbc057160258dff5c4')
out=Path(sys.argv[3]);S=np.load(out/'scores.npz',allow_pickle=False)
l=pd.read_csv(B.open('ledger.csv'))
dv=l[(l.partition=='development')&l.scenario.isin(['reference','weak','small'])]
assert len(dv)==54
def save(t,n):t.to_csv(out/(n+'.csv'),index=False)
def alloc(v,b):
 cut=np.sort(v)[-b];hi=v>cut+1e-12;ret=v>=cut-1e-12;mid=ret&~hi
 w=hi.astype(float)+mid*((b-hi.sum())/mid.sum())
 assert abs(w.sum()-b)<1e-9 and (w>=0).all() and (w<=1).all()
 return ret,w
def auc(v,pos,neg):
 if not neg.any() or not pos.any():return np.nan
 vs=np.sort(v[neg]);a=v[pos]
 val=(vs.searchsorted(a,'left')+vs.searchsorted(a,'right')).mean()/(2*len(vs))
 assert np.isclose(val,roc_auc_score(pos[pos|neg],v[pos|neg]))
 return val
screen=[];negative=[];rank=[]
arms=['full44','minus3','base26','pair17','CTS']
for r in dv.itertuples():
 raw=B.read('development/'+r.id+'/minimal.csv')
 assert hashlib.sha256(raw).hexdigest()==r.minimal_sha256
 M=np.loadtxt(io.BytesIO(raw),delimiter=',');d=r.d;ij=np.triu_indices(d,1)
 dist=shortest_path(M,directed=True,unweighted=True)
 assert np.isfinite(dist).sum()>=d
 reach=np.isfinite(dist)&(dist>0)
 assert not (reach&reach.T).any()
 direct=(M+M.T)[ij]>0;ind=((reach|reach.T)[ij])&~direct
 common=(reach.astype(int).T@reach>0)[ij]&~direct&~ind
 other=~(direct|ind|common)
 cats=[direct,ind,common,other]
 assert (np.sum(cats,axis=0)==1).all() and direct.sum()==M.sum()
 base=S[r.id+'__full44']
 for method in arms:
  v=S[r.id+'__'+method];assert np.isfinite(v).all()
  meta=dict(id=r.id,scenario=r.scenario,d=d,m=int(r.m),method=method)
  rank.append(dict(**meta,direct_indirect=auc(v,direct,ind),direct_common=auc(v,direct,common),indirect_common=auc(v,ind,common),direct_other=auc(v,direct,other),AP=average_precision_score(direct,v),rho_full=np.corrcoef(rankdata(v),rankdata(base))[0,1]))
  for b in [1,2,4,5,8]:
   ret,w=alloc(v,b*d);a,e,c,u=[w[j].sum() for j in cats]
   orig,_=alloc(base,b*d)
   screen.append(dict(**meta,b=b,actual=ret.sum(),recall=ret[direct].mean(),equal_recall=a/direct.sum(),
        direct=a,indirect=e,common=c,other=u,common_share_errors=c/(c+e+u) if c+e+u>1e-10 else np.nan,
        eligible_common=common.sum(),eligible_indirect=ind.sum(),eligible_direct=direct.sum(),
        actual_common=ret[common].sum(),actual_indirect=ret[ind].sum(),actual_other=ret[other].sum(),actual_hits=ret[direct].sum(),
        jaccard_full=(orig&ret).sum()/(orig|ret).sum(),common_rate=c/common.sum() if common.any() else np.nan))
  for take in [1,2,3]:
   _,q=alloc(v[~direct],take*d)
   z=[q[j[~direct]].sum()/(take*d) for j in cats[1:]]
   assert np.isclose(sum(z),1)
   negative.append(dict(**meta,take=take,indirect=z[0],common=z[1],other=z[2],pool_common=common.sum()/(~direct).sum()))
A,N,R=map(pd.DataFrame,(screen,negative,rank))
assert len(A)==1350 and len(N)==810 and len(R)==270
def reconcile(t,file,key):
 old=pd.read_csv(Z.open(file)).replace({'context_HGB':'full44'}).set_index(['id','method',key]).sort_index()
 cur=t.set_index(['id','method',key]).loc[old.index]
 assert old.index.is_unique and cur.index.equals(old.index)
 for c in old.columns:
  if old[c].dtype=='object':assert old[c].equals(cur[c])
  else:np.testing.assert_allclose(old[c],cur[c],atol=1e-12,rtol=0,equal_nan=True)
 print('MATCH',file,len(old),'all fields')
reconcile(A,'development.csv','b');reconcile(N,'nonedges.csv','take')
for x,name,k in [(A,'screen',['b']),(N,'nonedge',['take']),(R,'ranking',[])]:
 save(x,name)
 save(x.groupby(['m','method']+k).mean(numeric_only=True).reset_index(),name+'_means')
 keys=['m','scenario','d','method']+k
 save(x.groupby(keys).mean(numeric_only=True).reset_index(),name+'_cells')
print('AUC denominator counts')
print(R.groupby(['m','method']).count().to_string())
# One row per graph and method, held constant across all comparisons.
data=A[A.b==5].merge(R,on=list(meta),validate='one_to_one')
for k in [1,2,3]:
 data=data.merge(N[N['take']==k][list(meta)+['common','indirect','other']].rename(columns={j:f'neg{k}_{j}' for j in ('common','indirect','other')}),on=list(meta),validate='one_to_one')
metrics=['recall','equal_recall','common','indirect','other','common_rate','common_share_errors','direct_common','direct_indirect','indirect_common','direct_other','AP','neg1_common','neg1_indirect','neg1_other','neg2_common','neg3_common']
contrasts=[];paired=[]
for m in [1,4]:
 z=data[data.m==m].set_index(['method','scenario','d','id']).sort_index()
 rng=np.random.default_rng(71261+m)
 index=(np.arange(9)[None,:,None]*3+rng.integers(0,3,(10000,9,3))).reshape(10000,27)
 for a,b in [('full44','minus3'),('full44','base26'),('full44','pair17'),('minus3','base26'),('base26','pair17')]+[(arm,'CTS') for arm in arms[:-1]]:
  diff=z.loc[a,metrics]-z.loc[b,metrics]
  assert len(diff)==27 and diff.groupby(level=['scenario','d']).size().eq(3).all()
  paired.append(diff.reset_index().assign(m=m,a=a,b=b))
  for key in metrics:
   v=diff[key].to_numpy();v=v[np.isfinite(v)]
   lo,hi=np.quantile(v[index].mean(1),[.025,.975]) if len(v)==27 else (np.nan,np.nan)
   contrasts.append(dict(m=m,a=a,b=b,metric=key,n=len(v),delta=v.mean() if len(v) else np.nan,lo=lo,hi=hi,positive=sum(v>1e-12),tie=sum(abs(v)<=1e-12),negative=sum(v< -1e-12)))
save(pd.concat(paired),'paired')
T=pd.DataFrame(contrasts);save(T,'contrasts')
cols=['actual','recall','equal_recall','common','indirect','common_rate','direct_common','direct_indirect','indirect_common','AP','neg1_common','neg1_indirect','neg1_other','neg3_common','jaccard_full']
t=data.groupby(['m','method'])[cols].mean();save(t.reset_index(),'summary')
print(t.to_string())
print(T.query("m==4 and a=='full44' and b=='minus3'").to_string(index=False))
print('PASS: 54 roots; 5 arms; all checks')
