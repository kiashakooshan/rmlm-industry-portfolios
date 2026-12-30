"""Public Benchmark II screening pilot; no challenge arrays accessed."""
from pathlib import Path
import io,sys,zipfile,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from joblib import dump
ROOT=Path(__file__).resolve().parent

def features(x):
 n,d=x.shape;r=rankdata(x,axis=0);u=r/(n+1);z=np.log(n/(n+1-r));cols=[];gs=[]
 for q in [.7,.85,.95]:
  t=(u>q).astype(float);den=t.sum(0);g=(t.T@u+2)/(den[:,None]+4);o=t.T@t/np.maximum(np.sqrt(den[:,None]*den[None,:]),1);cols += [g,g.T,g-g.T,o];gs.append(g)
 def corr(v):
  v=v-v.mean(0);v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12);return v.T@v
 def partial(c,lam):
  inv=np.linalg.inv(c+lam*np.eye(d));return -inv/np.sqrt(np.diag(inv)[:,None]*np.diag(inv)[None,:])
 r=corr(u);l=corr(z);p=partial(r,.1);p2=partial(l,.1);cols += [r,l,p,p2,partial(l,.5)]
 # Tail max-plus singleton improvement under shared empirical common shock proxy.
 q=1-n**(-.3);v=np.exp(z);ix=(v>np.quantile(v,q,axis=0)).any(1);zz=z[ix];s=(v[ix]>1/(1-q)).sum(1).astype(float);s=(s-s.mean())/max(s.std(ddof=1),1e-12);k=len(zz)
 gain=np.empty((d,d));disp=np.empty((d,d))
 for j in range(d):
  base=np.maximum(np.quantile(zz[:,j],.05),s+np.quantile(zz[:,j]-s,.05));pred=zz+np.quantile(zz[:,j,None]-zz,.05,axis=0);err=np.abs(zz[:,j]-base).mean();gain[:,j]=np.log((err+1e-12)/(np.abs(zz[:,j,None]-np.maximum(base[:,None],pred)).mean(0)+1e-12));disp[:,j]=np.quantile(z[:,j,None]-z,.5,axis=0)-np.quantile(z[:,j,None]-z,.05,axis=0)
 cols += [gain,gain.T,gain-gain.T,disp,disp.T,disp-disp.T,np.full((d,d),np.log(n)),np.full((d,d),np.log(d)),np.full((d,d),np.log(k))]
 pair=np.stack(cols,axis=-1);ctx=[]
 for a in [np.maximum(2*gs[0]-1,0),np.maximum(2*gs[1]-1,0),gain.clip(0)/(1+gain.clip(0))]:
  a=a.copy();np.fill_diagonal(a,0);mx=np.zeros_like(a);common=np.zeros_like(a)
  for k in range(d):
   mx=np.maximum(mx,a[:,k,None]*a[None,k,:]);common=np.maximum(common,a[k,:,None]*a[k,None,:])
  ctx += [mx,mx.T,a-mx,common,np.broadcast_to(a.sum(0)[None,:]/d,(d,d)),np.broadcast_to(a.sum(1)[:,None]/d,(d,d))]
 return pair,np.concatenate([pair,np.stack(ctx,axis=-1)],axis=-1),gs[1],np.maximum(abs(p),abs(p2)),gain

def matrix(z,path):return np.loadtxt(io.BytesIO(z.read(path)),delimiter=',',ndmin=2)
def public(z,ledger,role):
 assert role in ['train','validation','development']
 for r in ledger[ledger.partition==role].itertuples():
  pre=f'{role}/{r.id}/';x=matrix(z,pre+'X.csv');y=matrix(z,pre+'truth.csv').astype(bool);mask=matrix(z,f'runs/{r.id}/screen.csv').astype(bool) if role!='train' else None
  yield r,x,y,mask

def fit(z,ledger):
 fs=[];ys=[];ws=[]
 for r,x,y,_ in public(z,ledger,'train'):
  m=~np.eye(len(y),dtype=bool);fs.append(features(x)[1][m]);ys.append(y[m]);ws.append(np.full(m.sum(),1/m.sum()))
 X=np.concatenate(fs);y=np.concatenate(ys);w=np.concatenate(ws);w/=w.mean();models={}
 for key,nf in [('pair_LR',26),('context_LR',44),('context_HGB',44)]:
  sc=StandardScaler().fit(X[:,:nf],sample_weight=w) if key.endswith('LR') else None
  clf=LogisticRegression(C=1,max_iter=400) if sc else HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=42,early_stopping=False)
  clf.fit(sc.transform(X[:,:nf]) if sc else X[:,:nf],y,sample_weight=w);models[key]=(sc,clf,nf);print('fit',key,len(y),flush=True)
 return models

def scores(f,models):
 d=len(f[2]);m=~np.eye(d,dtype=bool);out={'CTS':f[2].copy(),'partial':f[3].copy(),'single_gain':f[4].copy()}
 for key,(sc,clf,nf) in models.items():
  x=f[1][m,:nf];a=np.zeros((d,d));a[m]=clf.predict_proba(sc.transform(x) if sc else x)[:,1];out[key]=a
 for a in out.values():np.fill_diagonal(a,0)
 return out

def mask_top(s,budget):
 d=len(s);i,j=np.triu_indices(d,1);v=np.maximum(s,s.T)[i,j];a=np.zeros((d,d),bool);b=min(int(budget),len(v))
 if b:
  cut=np.partition(v,-b)[-b];keep=v>=cut-1e-12;a[i[keep],j[keep]]=True
 return a|a.T

def evaluate(z,ledger,role,models):
 rows=[];checks=[];cache={}
 for q,(r,x,y,official) in enumerate(public(z,ledger,role)):
  d=len(y);i,j=np.triu_indices(d,1);truth=y|y.T;b=int(official.sum()//2);out=scores(features(x),models);cache[r.id]=out
  for name,s in [('official',official.astype(float)),*out.items()]:
   for policy in (['official'] if name=='official' else ['matched','wide']):
    mask=official if name=='official' else mask_top(s,b if policy=='matched' else 5*d);hit=(mask&truth).sum()/2;count=mask.sum()/2;cap=np.minimum((y&mask).sum(0),10).sum()
    rows.append(dict(role=role,id=r.id,d=d,m=r.m,scenario=r.scenario,method=name,policy=policy,budget=count,screen_recall=hit/y.sum(),screen_precision=hit/max(count,1),ceiling=2*cap/(y.sum()+cap),skeleton_ap=average_precision_score(truth[i,j],np.maximum(s,s.T)[i,j]),directed_ap=average_precision_score(y[~np.eye(d,dtype=bool)],s[~np.eye(d,dtype=bool)])))
  if role=='development' and q%18==0:
   p=np.random.default_rng(42+q).permutation(d);inv=np.argsort(p);sp=scores(features(x[:,p]),models)
   for name,s in out.items():checks.append(dict(id=r.id,method=name,max_error=float(np.max(abs(s-sp[name][inv][:,inv]))),mask_equal=np.array_equal(mask_top(s,5*d),mask_top(sp[name],5*d)[inv][:,inv])))
  if (q+1)%36==0:print(role,q+1,flush=True)
 a=pd.DataFrame(rows);a.to_csv(ROOT/f'screen_{role}.csv',index=False);sm=a.groupby(['method','policy'])[['budget','screen_recall','screen_precision','ceiling','skeleton_ap','directed_ap']].mean();sm.to_csv(ROOT/f'screen_{role}_summary.csv');print(sm.to_string(),flush=True)
 if checks:pd.DataFrame(checks).to_csv(ROOT/'permutation.csv',index=False)
 np.savez_compressed(ROOT/f'scores_{role}.npz',**{f'{i}__{k}':v for i,s in cache.items() for k,v in s.items()})
 return sm

def main():
 z=zipfile.ZipFile(sys.argv[1]);ledger=pd.read_csv(io.BytesIO(z.read('ledger.csv')));checked=0
 for line in z.read('SHA256SUMS').decode().splitlines():
  h,p=line.split('  ',1)
  if p.startswith('challenge/'):continue
  assert hashlib.sha256(z.read(p)).hexdigest()==h,p;checked+=1
 print('public hashes',checked,flush=True);models=fit(z,ledger);dump(models,ROOT/'models.joblib');sm=evaluate(z,ledger,'validation',models);chosen=max(['pair_LR','context_LR','context_HGB'],key=lambda m:sm.loc[(m,'matched'),'screen_recall']);(ROOT/'selection.json').write_text(json.dumps({'screen':chosen,'wide':'5*d symmetric candidate pairs; include ties','challenge_arrays_read':False,'public_hashes':checked},indent=2));print('chosen',chosen,flush=True);evaluate(z,ledger,'development',models)
if __name__=='__main__':main()
