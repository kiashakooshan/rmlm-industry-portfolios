"""One-step audit only. Requires numpy, scipy. No fitting or changes to a saved graph."""
import io,zipfile,csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
root=Path(__file__).resolve().parent
tol=1e-9
def calc(X,A):
 n,d=X.shape
 V=n/(n+1-rankdata(X,axis=0))
 q=1-n**(-.3)
 V=V[(V>np.quantile(V,q,axis=0)).any(1)]
 z=np.log(V);k=len(z)
 s=(V>1/(1-q)).sum(1).astype(float);s=(s-s.mean())/max(s.std(ddof=1),1e-12)
 penalty=.5*(np.log(k)+2*np.log(d))
 reach=A.copy()
 for j in range(d):reach|=reach[:,j,None]&reach[j,None,:]
 assert not reach.diagonal().any()
 elig=~(A|reach.T|np.eye(d,dtype=bool))&(A.sum(0)<10)[None,:]
 gain=np.full((d,d),-np.inf)
 obj=0.
 for j in range(d):
  b=np.maximum(np.quantile(z[:,j],.05),s+np.quantile(z[:,j]-s,.05))
  P=(z+np.quantile(z[:,j,None]-z,.05,axis=0)).T
  f=np.maximum(b,P[A[:,j]].max(0)) if A[:,j].any() else b
  e=np.abs(z[:,j]-f).mean()+1e-12
  obj+=k*.5*np.log(e)+penalty*A[:,j].sum()
  idx=np.flatnonzero(elig[:,j])
  nu=np.abs(z[:,j]-np.maximum(f,P[idx])).mean(1)+1e-12
  gain[idx,j]=k*.5*np.log(e/nu)
 return obj,gain,penalty,reach
def f1(T,A):return 2*(T&A).sum()/(T.sum()+A.sum())
def audit(r,f):
 A=f['dag']; M=f['mask']; d=len(A)
 assert M.sum()==10*d and np.array_equal(M,M.T) and (A<=M).all() and not M.diagonal().any()
 obj,g,pen,reach=calc(f['X'],A)
 assert abs(obj-float(r['objective']))<1e-7
 T=f['target']
 assert abs(f1(T,A)-float(r['f1']))<1e-9
 if r['tie']=='True':return None
 legal=np.isfinite(g)
 assert g[M].max()<=pen+tol
 improve=g>pen+tol
 amber=(g>tol)&(g<=pen+tol)
 nofit=legal&(g<=tol)
 rec={k:r[k] for k in ['id','split','scenario','d','n','m']}
 rec.update(missed=int((T&~A).sum()),outside=int((T&~M).sum()),blocked=int((T&~A&~legal).sum()),blocked_out=int((T&~M&~legal).sum()),outside_found_all=int((T&~M&f['all_dag']).sum()),same=int(np.array_equal(A,f['all_dag'])),covered=int((f['all_dag']<=M).all()))
 for key,Q in [('fit',amber),('no',nofit),('plus',improve)]:
  for loc,S in [('in',M),('out',~M)]:
   rec[key+'_'+loc]=int((Q&S).sum());rec[key+'_'+loc+'_true']=int((Q&S&T).sum())
 assert rec['missed']==rec['blocked']+int((T&legal).sum())
 A1=A.copy()
 if improve.any() and (np.abs(g-g.max())<=tol).sum()==1:A1[np.unravel_index(g.argmax(),g.shape)]=True
 rec['one_step_pp']=100*(f1(T,A1)-f1(T,A))
 # Freeze final state. A scalar cutoff must accept a higher-gain false edge first.
 # Only legal, rejected, positive-fit, in-mask directions. Strict inequalities; ties separate.
 U=M&amber;pos=U&T;neg=U&~T
 competing=np.where(neg,g,-np.inf)
 for label,highest in [('child',competing.max(0)[None,:]),('graph',competing.max())]:
  rec[label+'_blocked']=int((pos&(highest>g+tol)).sum())
  rec[label+'_ties']=int((pos&np.isclose(highest,g,rtol=0,atol=tol)).sum())
 rec['mixed_children']=int((pos.any(0)&neg.any(0)).sum())
 rec['mixed_true']=int((pos&neg.any(0)[None,:]).sum())
 rec['wrong_first_children']=int((pos.any(0)&(competing.max(0)>np.where(pos,g,-np.inf).max(0)+tol)).sum())
 return rec
with zipfile.ZipFile(root/'public.zip') as archive,open(root/'public.csv') as m:
 rows=[]
 for record in csv.DictReader(m):
  with np.load(io.BytesIO(archive.read(record['id']+'.npz')),allow_pickle=False) as f:
   result=audit(record,f)
   if result is None:print('tie excluded',record['id'])
   else:rows.append(result)
assert len(rows)==107
def report(label,rr):
 def count(k):return sum(r[k] for r in rr)
 s={'subset':label,'graphs':len(rr)}
 s.update({k:count(k) for k in list(rows[0])[6:] if k!='one_step_pp'})
 s['mean_one_step_pp']=count('one_step_pp')/len(rr)
 for k in ['missed','fit_in_true','plus_out','plus_out_true','child_blocked','graph_blocked']:
  s['graphs_'+k]=sum(r[k]>0 for r in rr)
 s['graphs_fit_majority']=sum((r['fit_in_true']+r['fit_out_true'])*2>r['missed'] for r in rr)
 print(label,'missed, in-mask true, blocked child, graph, mixed, wrong first',*[s[k] for k in ['missed','fit_in_true','child_blocked','graph_blocked','mixed_children','wrong_first_children']])
 return s
summary=[report('all',rows)]
for key in ['split','m','d','scenario']:
 for v in sorted(set(r[key] for r in rows)):
  summary.append(report(key+'='+v,[r for r in rows if r[key]==v]))
s=summary[0]
assert [s[k] for k in ['missed','outside','blocked','fit_in_true','fit_out_true','plus_out_true','fit_in','fit_out']]==[5675,2929,14,2389,1552,202,17155,82122]
print(s)
for file,data in [('audit_by_graph.csv',rows),('audit_summary.csv',summary)]:
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=data[0]);w.writeheader();w.writerows(data)
 path=root.parent/'tables'/file
 if '--write' in sys.argv:path.write_bytes(b.getvalue().encode())
 else:assert path.read_bytes()==b.getvalue().encode(),file
