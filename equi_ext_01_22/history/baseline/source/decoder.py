"""Shared max-plus objective with screening/penalty ablations on public Benchmark II."""
from pathlib import Path
import sys,io,json,zipfile,time
import numpy as np,pandas as pd,networkx as nx
from scipy.stats import rankdata
from pilot import matrix,mask_top
ROOT=Path(__file__).resolve().parent

def prep(x):
 n,d=x.shape;v=n/(n+1-rankdata(x,axis=0));q=1-n**(-.3);mask=(v>np.quantile(v,q,axis=0)).any(1);z=np.log(v[mask]);s=(v[mask]>1/(1-q)).sum(1).astype(float);s=(s-s.mean())/max(s.std(ddof=1),1e-12);k=len(z);base=np.empty((d,k));pred=np.empty((d,d,k))
 for j in range(d):
  base[j]=np.maximum(np.quantile(z[:,j],.05),s+np.quantile(z[:,j]-s,.05));pred[j]=(z+np.quantile(z[:,j,None]-z,.05,axis=0)).T
 return z,base,pred

def prior(s):
 m=~np.eye(len(s),dtype=bool);a=np.zeros_like(s);a[m]=2*(rankdata(s[m])-.5)/m.sum()-1;return a

def solve(z,base,pred,mask,gamma,prior_score=None,alpha=0):
 """Cached max-plus add/delete/reverse search. Stop on ambiguous best moves."""
 k,d=z.shape;pen=.5*(np.log(k)+2*gamma*np.log(d));cost=np.zeros((d,d)) if prior_score is None else alpha*pen*prior_score
 a=np.zeros((d,d),bool);parents=[set() for _ in range(d)];cur=np.zeros(d);add=np.full((d,d),np.inf);delete=np.full((d,d),np.inf)
 def env(j,ps):return np.maximum(base[j],pred[j,list(ps)].max(0)) if ps else base[j]
 def score(j,ps):return .5*k*np.log(np.mean(np.abs(z[:,j]-env(j,ps)))+1e-12)+pen*len(ps)-cost[list(ps),j].sum()
 def refresh(j):
  ps=parents[j];cur[j]=score(j,ps);add[:,j]=np.inf;delete[:,j]=np.inf
  if len(ps)<10:
   ids=np.flatnonzero(mask[:,j]&~a[:,j]);fit=np.maximum(env(j,ps),pred[j,ids]);add[ids,j]=.5*k*np.log(np.mean(np.abs(z[:,j]-fit),axis=1)+1e-12)+pen*(len(ps)+1)-cost[list(ps),j].sum()-cost[ids,j]-cur[j]
  for i in ps:delete[i,j]=score(j,ps-{i})-cur[j]
 for j in range(d):refresh(j)
 history=[cur.sum()];tie=False
 for step in range(1000):
  # Reachability using DAG dynamic programming in reverse topological order.
  G=nx.from_numpy_array(a,create_using=nx.DiGraph);reach=a.copy()
  for j in reversed(list(nx.topological_sort(G))):
   ids=np.flatnonzero(a[j]);
   if len(ids):reach[j]|=np.any(reach[ids],axis=0)
  adds=np.where(reach.T,np.inf,add);rev=np.full_like(add,np.inf)
  ii,jj=np.where(a);possible=np.isfinite(add[jj,ii]);ii=ii[possible];jj=jj[possible]
  if len(ii):
   # remove direct edge from the alternative-path test
   alt=a[ii].copy();alt[np.arange(len(ii)),jj]=False;valid=~np.any(alt&reach[:,jj].T,axis=1);i=ii[valid];j=jj[valid];rev[i,j]=delete[i,j]+add[j,i]
  vals=np.stack([adds,delete,rev]);best=vals.min()
  if best>=-1e-9:break
  ids=np.argwhere(np.abs(vals-best)<=1e-9)
  if len(ids)>1:tie=True;break
  op,i,j=ids[0]
  if op==0:a[i,j]=1;parents[j].add(i)
  else:a[i,j]=0;parents[j].remove(i)
  if op==2:a[j,i]=1;parents[i].add(j);refresh(i)
  refresh(j);history.append(cur.sum());assert history[-1]<history[-2]-1e-9
 else:raise RuntimeError('step cap')
 assert nx.is_directed_acyclic_graph(G) and np.all(a<=mask) and not a.diagonal().any()
 return a,tie,history[-1]

def metric(y,a,mi=None):
 tp=(y&a).sum();return dict(f1=2*tp/max(y.sum()+a.sum(),1),precision=tp/max(a.sum(),1),recall=tp/y.sum(),edges=int(a.sum()),minimal_f1=2*(mi&a).sum()/max(mi.sum()+a.sum(),1) if mi is not None else np.nan,shd=int(((y|y.T)!=(a|a.T)).sum()/2+(y&a.T).sum()))

def run(role,archive):
 z=zipfile.ZipFile(archive);ledger=pd.read_csv(io.BytesIO(z.read('ledger.csv')));chosen=json.loads((ROOT/'selection.json').read_text())['screen'];scores=np.load(ROOT/f'scores_{role}.npz');assert role in ['validation','development']
 if role=='validation':settings=[('official_mask',3,0),('CTS',1,0),('CTS',3,0),('learned',1,0),('learned',3,0),('CTS_prior',1,.5),('CTS_prior',3,.5),('learned_prior',1,.5),('learned_prior',3,.5)]
 else:settings=json.loads((ROOT/'decoder_selection.json').read_text())['settings']
 rows=[];checks=[];preds={}
 if (ROOT/f'decoder_{role}.csv').exists():
  rows=pd.read_csv(ROOT/f'decoder_{role}.csv').to_dict('records')
 done={v['id'] for v in rows}
 for q,r in enumerate(ledger[ledger.partition==role].itertuples()):
  if r.id in done:continue
  pre=f'{role}/{r.id}/';x=matrix(z,pre+'X.csv');y=matrix(z,pre+'truth.csv').astype(bool);mi=matrix(z,pre+'minimal.csv').astype(bool) if pre+'minimal.csv' in z.NameToInfo else None;official=matrix(z,f'runs/{r.id}/screen.csv').astype(bool);orig=matrix(z,f'runs/{r.id}/dag3.csv').astype(bool);d=len(y);cts=scores[f'{r.id}__CTS'];learned=scores[f'{r.id}__{chosen}'];zz,base,pred=prep(x)
  for name,gm,alpha in settings:
   mask=official if name=='official_mask' else mask_top(cts if name=='CTS' else learned,5*d);pp=prior(cts if name=='CTS_prior' else learned) if alpha else None;t=time.perf_counter();a,tie,obj=solve(zz,base,pred,mask,gm,pp,alpha);rows.append(dict(role=role,id=r.id,d=d,m=r.m,scenario=r.scenario,method=name,gamma=gm,alpha=alpha,tie=tie,objective=obj,runtime=time.perf_counter()-t,official_dag_equal=np.array_equal(a,orig) if name=='official_mask' else None,**metric(y,a,mi)))
   if role=='development':preds[f'{r.id}__{name}']=a
   if role=='development' and q%18==0:
    p=np.random.default_rng(763+q).permutation(d);inv=np.argsort(p);zp,bp,prp=prep(x[:,p]);ap,tp,op=solve(zp,bp,prp,mask[p][:,p],gm,pp[p][:,p] if pp is not None else None,alpha);checks.append(dict(id=r.id,method=name,equal=np.array_equal(a,ap[inv][:,inv]),objective_error=abs(obj-op)))
  if (q+1)%12==0:print(role,q+1,flush=True);pd.DataFrame(rows).to_csv(ROOT/f'decoder_{role}.csv',index=False)
 df=pd.DataFrame(rows);df.to_csv(ROOT/f'decoder_{role}.csv',index=False);sm=df.groupby(['method','gamma','alpha'])[['f1','minimal_f1','precision','recall','edges','tie','shd','runtime']].mean();sm.to_csv(ROOT/f'decoder_{role}_summary.csv');print(sm.to_string(),flush=True)
 if role=='validation':
  a=sm.f1;g=max([1,3],key=lambda g:(a.loc[('learned',g,0)],g));cg=max([1,3],key=lambda g:(a.loc[('CTS',g,0)],g));locked=[('official_mask',3,0),('CTS',cg,0),('learned',g,0),('CTS_prior',g,.5),('learned_prior',g,.5)];(ROOT/'decoder_selection.json').write_text(json.dumps({'settings':locked,'selection':'validation F1, gamma selected separately for CTS and learned screening; equal gamma for same-mask prior ablations'},indent=2));print('locked',locked,flush=True)
 else:
  pd.DataFrame(checks).to_csv(ROOT/'decoder_permutation_resumed.csv',index=False)
  # A resumed run does not contain every prediction in RAM. Never export an incomplete prediction bundle.
  if len(preds)==108*len(settings):np.savez_compressed(ROOT/'development_predictions.npz',**preds)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
