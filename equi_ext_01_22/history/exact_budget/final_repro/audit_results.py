from pathlib import Path
import hashlib, io, zipfile, json, sys, platform
import numpy as np,pandas as pd, networkx as nx
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'));sys.path.insert(0,str(ROOT/'reference'))
from decoder import prep
from run_decoder_audit import exact_mask,fixed
from pilot import features,scores
import v63_reference as ref
import joblib
out=ROOT/'analysis';out.mkdir(exist_ok=True)
df=pd.concat([pd.read_csv(ROOT/f'results_{s}/per_graph.csv') for s in ['dev','val']],ignore_index=True)
assert len(df)==1404 and not df.status.str.contains('failure').any()
rows=[];over=[];checks=[];ties=[]
rng=np.random.default_rng(73144)
models=joblib.load(ROOT/'source/models.joblib')
with zipfile.ZipFile(ROOT/'public_clean_panel.zip') as z:
 ledger=pd.read_csv(io.BytesIO(z.read('ledger.csv')))
 for r in ledger.itertuples():
  prefix=f'{r.partition}/{r.id}/'; data={}
  for name in ['X','truth','minimal']:
   b=z.read(prefix+name+'.csv');assert hashlib.sha256(b).hexdigest()==getattr(r,name+'_sha256');data[name]=np.loadtxt(io.BytesIO(b),delimiter=',',ndmin=2)
  x=data['X'];y=data['minimal'].astype(bool);gen=data['truth'].astype(bool);d=r.d
  assert np.all(y<=gen) and nx.is_directed_acyclic_graph(nx.from_numpy_array(gen,create_using=nx.DiGraph))
  folder=ROOT/('results_dev' if r.partition=='development' else 'results_val');p=folder/f'{r.id}.npz';manifest={line.split()[1]:line.split()[0] for line in (folder/'PREDICTIONS.sha256').read_text().splitlines()};assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[p.name]
  zz,bp,pp=prep(x); k=len(zz);pen=.5*(np.log(k)+2*np.log(d));f=np.load(p);sub=df[df.id==r.id]
  for q in sub.itertuples():
   a=f[q.method+'__dag'];m=f[q.method+'__mask'];assert a.dtype==bool and m.dtype==bool and np.array_equal(m,m.T) and not m.diagonal().any() and np.all(a<=m) and nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph)) and a.sum(0).max()<=10
   assert m.sum()//2==(d*(d-1)//2 if q.method=='all_pairs' else 5*d)==q.budget
   T=y.sum();H=(m&y).sum();cap=np.minimum((m&y).sum(0),10).sum();tp=(a&y).sum();A=a.sum();shd=((y|y.T)!=(a|a.T)).sum()/2+(y&a.T).sum()
   met=[2*tp/(T+A),tp/max(A,1),tp/T,shd,H/T,2*H/(T+H),2*cap/(T+cap)]
   assert np.allclose(met,[q.f1,q.precision,q.recall,q.shd,q.screen_recall,q.ceiling,q.capped_ceiling],atol=1e-12,rtol=0)
   assert abs(2*(gen&a).sum()/(gen.sum()+A)-q.generating_f1)<1e-12
   obj=0.
   for j in range(d):
    ps=np.flatnonzero(a[:,j]);v=np.maximum(bp[j],pp[j,ps].max(0)) if len(ps) else bp[j];obj+=.5*k*np.log(np.mean(np.abs(zz[:,j]-v))+1e-12)+pen*len(ps)
   assert abs(obj-q.objective)<1e-7
   checks.append(dict(id=r.id,method=q.method,objective_abs_error=abs(obj-q.objective),acyclic=True,empty=not A))
  h=f['HGB__mask'];l=f['LR__mask'];ha=f['HGB__dag'];la=f['LR__dag'];inter=int((h&l).sum()/2);union=int((h|l).sum()/2);exh=h&~l;exl=l&~h;B=int(h.sum()/2)
  over.append(dict(id=r.id,split=r.partition,d=d,m=r.m,intersection=inter,union=union,budget=B,intersection_fraction=inter/B,jaccard=inter/union,HGB_exclusive=int(exh.sum()/2),LR_exclusive=int(exl.sum()/2),HGB_exclusive_used=int((exh&ha).sum()),LR_exclusive_used=int((exl&la).sum()),identical_dag=np.array_equal(ha,la)))
  # One predetermined representative per development design cell; examine exact CTS tie band and transformations.
  if r.partition=='development' and r.id.endswith('_0'):
   s=scores(features(x),models)['CTS'];i,j=np.triu_indices(d,1);v=np.maximum(s,s.T)[i,j];cut=np.partition(v,-5*d)[-5*d];boundary=np.count_nonzero(abs(v-cut)<=1e-12);strict=np.count_nonzero(v>cut+1e-12);base=exact_mask(s,x,5*d)
   pnode=rng.permutation(d);inv=np.argsort(pnode);pobs=rng.permutation(len(x));scale=np.exp(rng.uniform(-2,2,d))
   for mode,xx in [('node',x[:,pnode]),('row',x[pobs]),('positive_scale',x*scale)]:
    ss=scores(features(xx),models)['CTS'];mm=exact_mask(ss,xx,5*d)
    if mode=='node':mm=mm[inv][:,inv];ss=ss[inv][:,inv]
    ties.append(dict(id=r.id,mode=mode,boundary_pairs=boundary,boundary_slots=5*d-strict,mask_equal=np.array_equal(base,mm),mask_pairs_changed=int((base!=mm).sum()/2),max_score_error=np.max(abs(s-ss))))
pd.DataFrame(checks).to_csv(out/'checks.csv',index=False);ov=pd.DataFrame(over);ov.to_csv(out/'overlap_per_graph.csv',index=False);pd.DataFrame(ties).to_csv(out/'tie_diagnostic.csv',index=False)
res=[]
for split,g in ov.groupby('split'):
 res.append(dict(split=split,graphs=len(g),total_budget=g.budget.sum(),intersection=g.intersection.sum(),union=g.union.sum(),macro_intersection_fraction=g.intersection_fraction.mean(),pooled_intersection_fraction=g.intersection.sum()/g.budget.sum(),macro_jaccard=g.jaccard.mean(),pooled_jaccard=g.intersection.sum()/g.union.sum(),HGB_exclusive=g.HGB_exclusive.sum(),LR_exclusive=g.LR_exclusive.sum(),HGB_exclusive_used=g.HGB_exclusive_used.sum(),LR_exclusive_used=g.LR_exclusive_used.sum(),identical_dag=g.identical_dag.sum()))
pd.DataFrame(res).to_csv(out/'overlap_summary.csv',index=False)
cols=['f1','generating_f1','screen_recall','ceiling','capped_ceiling','precision','recall','shd','edges','objective','decoder_seconds','budget','feature_bundle_seconds','prep_seconds']
for grouping,name in [(['split','method'],'summary'),(['split','m','method'],'density'),(['split','d','method'],'dimension'),(['split','scenario','method'],'scenario')]:df.groupby(grouping)[cols].mean().to_csv(out/f'{name}.csv')
# stratified bootstrap; paired by graph; same indices within cells across methods; descriptive.
for split,g in df.groupby('split'):
 w=g.pivot(index=['scenario','d','m','id'],columns='method',values=['f1','objective','decoder_seconds']).sort_index();cells=[np.array(ix) for ix in w.reset_index().groupby(['scenario','d','m']).indices.values()]; assert len(cells)==18 and all(len(ix)==3 for ix in cells)
 for scope,sel in [('all',np.ones(len(w),bool)),('sparse',w.index.get_level_values('m')==1),('dense',w.index.get_level_values('m')==4)]:
  idx=np.concatenate([rng.choice(ix,(10000,len(ix))) for ix in cells if sel[ix[0]]],axis=1)
  for a,b in [('HGB','log_pareto_partial_signed'),('LR','log_pareto_partial_signed'),('HGB','LR'),('HGB','CTS'),('HGB','all_pairs'),('LR','all_pairs'),('log_pareto_partial_signed','all_pairs')]:
   for metric in ['f1','objective','decoder_seconds']:
    delta=(w[metric][a]-w[metric][b]).to_numpy();v=delta[sel];ci=np.quantile(delta[idx].mean(1),[.025,.975]);rows.append(dict(split=split,scope=scope,a=a,b=b,metric=metric,n=len(v),delta=v.mean(),sd=v.std(ddof=1),lo=ci[0],hi=ci[1],wins=(v>1e-9).sum(),ties=(abs(v)<=1e-9).sum(),losses=(v<-1e-9).sum()))
pd.DataFrame(rows).to_csv(out/'paired_bootstrap.csv',index=False)
# Reference source-level orientation test. Child/source coefficients, source/child output tuples.
A=np.array([[1,0,0],[.8,1,0],[.64,.8,1.]])
assert ref.margins_reference(A,delta=.01)['edges']=={(0,1),(1,2)}
A[2,0]=.70;assert ref.margins_reference(A,delta=.01)['edges']=={(0,1),(1,2),(0,2)}
X=np.array([[1.,2.],[2.,2.],[3.,4.]])
from scipy.stats import rankdata
assert np.allclose(ref.frechet_reference(X),(-np.log(rankdata(X,method='max',axis=0)/4))**(-.5))
(out/'reference_checks.txt').write_text('PASS: asymmetric coefficient chain with .64 redundant and .70 retained (delta .01); source-child tuples. PASS: equation 29 max-rank Frechet transform on tied toy input. Historical R fixture archive and original full selection driver not supplied; no end-to-end claim.\n')
print('verified',len(checks),'predictions, max objective error',max(c['objective_abs_error'] for c in checks));print(pd.DataFrame(res).to_string(index=False));print(pd.DataFrame(ties).groupby('mode').mask_equal.agg(['sum','count']));print(pd.DataFrame(rows).query("scope=='all' and metric=='f1'").to_string(index=False))
