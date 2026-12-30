from pathlib import Path
import sys,hashlib,json,numpy as np,pandas as pd,networkx as nx
from fractions import Fraction as F
B,O,D=map(Path,sys.argv[1:4])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=(O/'PREDICTIONS.sha256').read_text().splitlines()
assert len(m)==16 and all(sha(O/l.split()[1])==l.split()[0] for l in m)
print('Verified',sha(O/'PREDICTIONS.sha256'))
D.mkdir(exist_ok=True)
def met(a,t):
 assert a.shape==t.shape and nx.is_directed_acyclic_graph(nx.DiGraph(a))
 p,q,c=map(int,[a.sum(),t.sum(),(a&t).sum()])
 rev=int((a&t.T).sum())
 return dict(edges=p,tp=c,fp=p-c,fn=q-c,precision=c/p if p else 0,recall=c/q,f1=2*c/(p+q),shd=p+q-2*c-rev)
def verify(g,j):
 ls={}
 for row in j['grid']:
  b,r,d=[row[k] for k in ['base','r','delta']]
  a=g[f'g{r}_{d}'];s=F()
  for i in range(b,b+10,2):
   u=g[f'g{i}_{d}'];n=int(a.sum()+u.sum())
   s+=F(int(np.triu((a!=u)|(a.T!=u.T),1).sum()),n or 1)
  assert s==F(row['loss']);ls[b,r,d]=s
 tied=sorted(k for k,v in ls.items() if v==min(ls.values()))
 assert len(ls)==100 and tied==list(map(tuple,j['ties'])) and tied[0]==tuple(j['selected'])
 _,r,d=tied[0];assert np.array_equal(g['reference'],g[f'g{r}_{d}'])
h=pd.read_csv(B/'historical_metrics_selected.csv');a=np.load(B/'archived_predictions_selected.npz')
results=[];audit=[];runs=[]
for l in pd.read_csv(B/'ledger_selected.csv').itertuples():
 x=l.id;u=B/'panel/targets'/(l.base+'.npz')
 assert sha(u)==l.target_sha256 and sha(B/'panel/inputs'/(x+'.csv'))==l.input_sha256
 t=np.load(u);w=t['weights'];y=t['minimal'];assert np.array_equal(w>0,t['truth'])
 p=w.copy()
 for k in nx.topological_sort(nx.DiGraph(w)):p=np.maximum(p,p[:,k,None]*p[k,None,:])
 alt=(w[:,:,None]*p[None,:,:]).max(1)
 assert np.array_equal(y,w>alt)
 for r in h[h.id==x].itertuples():
  v=met(a[x+'__'+r.model+'__'+r.decoder],t['truth' if r.target=='generating' else 'minimal'])
  diff={k:abs(n-getattr(r,k)) for k,n in v.items()}
  audit.append(dict(id=x,model=r.model,decoder=r.decoder,target=r.target,**diff))
 j=json.loads((O/(x+'.json')).read_text());g=np.load(O/(x+'.npz'))
 assert j['failures']==0 and j['exact_status']==j['reference_status']=='ok'
 verify(g,j)
 assert int(g['mask'].sum())==10*l.d
 runs.append(dict(id=x,d=l.d,topology=l.topology,rep=l.rep,truth=y.sum(),r=j['selected'][1],delta=j['selected'][2],ties=len(j['ties']),fail=j['failures'],reference_s=j['reference_s'],exact_s=j['exact_s']))
 for name,z in [('Eq32',g['reference']),('exact',g['exact']),('direct',a[x+'__hgb__direct']),('conditional',a[x+'__hgb__conditional'])]:
  results.append(dict(id=x,method=name,**met(z,y)))
df=pd.DataFrame(audit);print(len(df),df.max(numeric_only=True));df.to_csv(D/'errors.csv',index=False)
runs=pd.DataFrame(runs);r=pd.DataFrame(results);r.to_csv(D/'graphs.csv',index=False);runs.to_csv(D/'runs.csv',index=False)
s=r.groupby('method').mean(numeric_only=True);s.to_csv(D/'macro.csv');print(s.to_string());print(runs.join(r.pivot(index='id',columns='method',values='f1'),on='id').to_string());print(runs[['reference_s','exact_s']].sum())
assert len(df)==352 and df.max(numeric_only=True).max()<1e-10
