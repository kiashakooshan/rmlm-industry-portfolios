"""Usage: infer.py fixtures legacy public_reference_pilot out workers. X only."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np, pandas as pd, hashlib, io, time, json, joblib, networkx as nx,multiprocessing as mp
from fractions import Fraction
assert __debug__
F,L,B,O=map(Path,sys.argv[1:5])
sha=lambda b:hashlib.sha256(b).hexdigest()
sources={'CJS_functions_code.R':'34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83','v63_reference.py':'1786de3de2a496d9c320136fb12be3855e001d7968f665969d65d227594a319f','pilot.py':'9d500881a94c4c6b044e9cb898ab8be305288ba0b72a085509ff7411f72d92ca','decoder.py':'2e09482743f4c8bb00d543ae65b3fe2058d473273d4af80baef82c609f0dcb33','run_decoder_audit.py':'9292d2171b532c41bfe2043b9703e4319190debb4c0832db3ed6f3ed38997329','models.joblib':'a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'}
for name,h in sources.items():
 p=F/'code'/name if name in ['CJS_functions_code.R','v63_reference.py'] else L/'source'/name
 assert sha(p.read_bytes())==h
sys.path[:0]=[str(F/'code'),str(L/'source')]
import v63_reference as ref,run_decoder_audit as ran
model=joblib.load(L/'source/models.joblib')['context_HGB']
def pair(e):return {tuple(sorted(k)) for k in e}
def dist(e,f):
 return Fraction(len(pair(e)^pair(f))+len(e&{(j,i) for i,j in f}),len(e)+len(f) or 1)
def losses(group):
 return [sum(dist(a,b) for j,b in enumerate(group) if i!=j) for i,a in enumerate(group)]
def adj(e,d):
 a=np.zeros((d,d),bool)
 for i,j in e:a[i,j]=True
 if not nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph)):raise ValueError('cycle')
 return a
def tests():
 a,b,c={(0,1)},{(1,0)},set()
 assert dist(a,b)==Fraction(1,2) and dist(c,c)==0 and dist(c,a)==1
 assert losses([a,a,a,b,c])==[Fraction(3,2)]*3+[Fraction(5,2),4]
 co=np.eye(3);co[0,2]=co[1,0]=0.5;co[1,2]=.25
 assert ref.margins_reference(co,0)['edges']=={(2,0),(0,1)}
 assert adj(ref.margins_reference(co,0)['edges'],3).tolist()==[[0,1,0],[0,0,0],[1,0,0]]
 co[1,2]=.31;assert (2,1) in ref.margins_reference(co,.01)['edges']
 try:adj({(1,2),(2,1)},3)
 except ValueError:pass
 else:raise AssertionError()
 print('PASS reversal, empty, centroid, asymmetric source/child, strict boundary, cycle',flush=True)
def grid(x,res,data):
 f=ref.frechet_reference(x);q=ref.order_reference(f,250,a=1.3,eps=.1)
 res['order']=q['order'];res['groups']=q['groups']
 trials=[];edges={};d=x.shape[1]
 for base in range(50,100,10):
  for r in range(base,base+10,2):
   error=''
   try:
    a=ref.coefficient_reference(f,r,q['groups'],q['order'])['A']
    if not np.isfinite(a).all():raise ValueError('nonfinite')
   except Exception as err:error=repr(err)
   for delta in [0,.025,.05,.1]:
    k=(base,r,delta);t={'base':base,'r':r,'delta':delta,'error':error};trials.append(t)
    if error:continue
    try:
     e=ref.margins_reference(a,delta)['edges'];v=adj(e,d)
     data[f'g{r}_{delta}']=v;edges[k]=e;t['size']=len(e)
    except Exception as err:t['error']=repr(err)
 res['grid']=trials;res['failures']=100-len(edges)
 if len(edges)!=100:raise ValueError('incomplete grid')
 score={};winners=[]
 for base in range(50,100,10):
  for delta in [0,.025,.05,.1]:
   keys=[(base,r,delta) for r in range(base,base+10,2)]
   ls=losses([edges[k] for k in keys]);score.update(zip(keys,ls))
   winners.extend(k for k,z in zip(keys,ls) if z==min(ls))
 best=min(score[k] for k in winners);ties=sorted(k for k in winners if score[k]==best)
 for t in trials:
  k=t['base'],t['r'],t['delta'];t.update(loss=str(score[k]),local=k in winners,global_min=k in ties)
 res.update(minimum=str(best),ties=ties,selected=ties[0])
 return adj(edges[ties[0]],d)
def run(row):
 name=row.id;raw=(B/'panel/inputs'/(name+'.csv')).read_bytes()
 assert sha(raw)==row.input_sha256
 x=np.loadtxt(io.BytesIO(raw),delimiter=',');assert x.shape==(2048,row.d) and np.isfinite(x).all()
 res={'id':name,'input':sha(raw),'d':row.d};data={}
 for method in ['exact','reference']:
  start=time.perf_counter()
  try:
   if method=='exact':
    s=ran.scores(ran.features(x),{'context_HGB':model})['context_HGB'];mask=ran.exact_mask(s,x,5*row.d)
    a,tie,obj=ran.solve(*ran.prep(x),mask,1,None,0);assert (a<=mask).all() and a.sum(0).max()<=10
    data['mask']=mask;res['decoder_stop']=bool(tie)
   else:a=grid(x,res,data)
   assert nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph))
   data[method]=a;res[method+'_status']='ok';res[method+'_sha']=sha(a.tobytes())
  except Exception as err:res[method+'_status']=repr(err)
  res[method+'_s']=time.perf_counter()-start
 np.savez_compressed(O/(name+'.npz'),**data);(O/(name+'.json')).write_text(json.dumps(res,indent=1,default=int))
 return [name,res['reference_status'],res.get('selected'),len(res.get('ties',[])),res['reference_s'],res['exact_status']]
if __name__=='__main__':
 tests();O.mkdir(exist_ok=False)
 rows=pd.read_csv(B/'ledger_selected.csv',usecols=['id','input_sha256','d']);assert len(rows)==rows.id.nunique()==8
 with mp.get_context('fork').Pool(int(sys.argv[5])) as pool:
  from types import SimpleNamespace
  for r in pool.imap_unordered(run,[SimpleNamespace(**v) for v in rows.to_dict("records")]):print(r,flush=True)
 (O/'PREDICTIONS.sha256').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(O.iterdir())))
 print('Frozen',sha((O/'PREDICTIONS.sha256').read_bytes()))
