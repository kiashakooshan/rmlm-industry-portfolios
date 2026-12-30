from generate import *
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('error', ConvergenceWarning)
sg=list(range(47));net=sg+[48]
cols={'sg':sg,'in':sg+[47],'net':net,'empty':net+[50],'full':net+[49],'both':net+[49,47],'pure':net+[51]}
def fit(train,c):
 x=np.vstack([q['F'][:,c] for q in train])
 y=np.concatenate([q['y'] for q in train]);w=np.concatenate([np.full(len(q['y']),1/len(q['y'])) for q in train if len(q['y'])])
 w=w/w.mean()
 sc=StandardScaler().fit(x,sample_weight=w)
 lr=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(sc.transform(x),y,sample_weight=w)
 assert lr.n_iter_[0]<2000
 def prob(q):
  if not len(q['edges']):return np.empty(0)
  return lr.predict_proba(sc.transform(q['F'][:,c]))[:,1]
 return prob
def choose():
 L=cache(0);pred=[{} for q in L]
 for k in range(4):
  tr=[q for q in L if q['meta']['rep']%4!=k]
  for name,cc in cols.items():
   pr=fit(tr,cc)
   for i,q in enumerate(L):
    if q['meta']['rep']%4==k:pred[i][name]=pr(q)
 rows=[];gam={};cuts={};zs=[];targets={}
 for n in (64,192):
  ids=[i for i,q in enumerate(L) if q['meta']['n']==n];vals=[]
  for gamma in grid:
   val=np.mean([metrics(L[i]['T'],L[i]['all'][gamma])['f1'] for i in ids])
   vals.append((val,gamma));zs.append(dict(n=n,gamma=gamma,f1=val))
  gam[n]=max(vals)[1]
  for name in ['net']+[x for x in cols if x!='net']:
   cuts0=[x/100 for x in range(101)]+[2.]
   arr=[]
   for i in ids:
    q=L[i];s=pred[i][name];oldlen=None;result=[]
    for cut in cuts0:
     le=np.count_nonzero(s>=cut)
     if le!=oldlen:
      A=propose(q,s,cut);t=metrics(q['T'],A)
      value=(t['recall'],(t['pred']-t['tp'])/q['meta']['d'])
      oldlen=le
     result.append(value)
    arr.append(result)
   v=np.mean(arr,0)
   if name=='net':targets[n]=v[50,0]-.005
   possible=[]
   for cut,(rec,fp) in zip(cuts0,v):
    rows.append(dict(n=n,method=name,threshold=cut,recall=rec,fpd=fp,target=targets[n]))
    if rec>=targets[n]:possible.append((-fp,rec,cut))
   assert possible
   cuts[name+str(n)]=max(possible)[-1]
 write('train_grid.csv',rows);write('train_gamma.csv',zs)
 (out/'choices.json').write_text(json.dumps(dict(gamma=gam,cuts=cuts,targets=targets),indent=2))
 print((out/'choices.json').read_text())
def score():
 ct=json.loads((out/'choices.json').read_text());L=cache(0)
 models={s:fit(L,c) for s,c in cols.items()};rows=[];candidates=[]
 for q in cache(1):
  meta=q['meta'];n=str(meta['n']);d=meta['d'];T=q['T'];anc=reach(T)
  shared=(anc.T.astype(int)@anc.astype(int))>0
  def kind(i,j):
   if T[i,j]:return 'direct'
   if anc[i,j]:return 'indirect'
   if anc[j,i]:return 'reverse_path'
   if shared[i,j]:return 'shared_only'
   return 'other'
  def save(label,A,mask,s=None,tie=False):
   assert (A<=mask).all() and A.sum(0).max()<=10;reach(A)
   z=metrics(T,A);fp=z['pred']-z['tp']
   r={k:meta[k] for k in ('id','d','n','m','rep')}
   r.update(method=label,**z,fp=fp,fpd=fp/d,added=(A&~q['A']).sum(),hits=(A&~q['A']&T).sum(),tie=int(tie))
   r.update(dict(zip(['mixed','top','auc'],ranking(q,s) if s is not None else ['','',''])))
   for group in ['indirect','reverse_path','shared_only','other']:
    r[group]=sum(kind(i,j)==group for i,j in zip(*np.where(A&~T)))
   assert sum(r[g] for g in ['indirect','reverse_path','shared_only','other'])==fp
   rows.append(r)
  save('base',q['A'],q['mask'],tie=meta['tie'])
  save('fitpen',q['fitpen'],q['mask'],tie=meta['fit_tie'])
  for lab,h in [('allbase',1),('allpen',ct['gamma'][n])]:save(lab,q['all'][h],q['allmask'],tie=q['ties'][h])
  scores={s:model(q) for s,model in models.items()}
  limit=min([d//4]+[int((propose(q,s,-1)&~q['A']).sum()) for s in scores.values()])
  for label,s in scores.items():
   save('fixed_'+label,propose(q,s,.5),q['mask'],s)
   save('op_'+label,propose(q,s,ct['cuts'][label+n]),q['mask'])
   A=propose(q,s,-1,limit);assert (A&~q['A']).sum()==limit
   save('eq_'+label,A,q['mask'])
  for ix,(i,j) in enumerate(q['edges']):
   candidates.append(dict(id=meta['id'],i=i,j=j,kind=kind(i,j),parents=q['A'][:,j].sum(),**dict(zip(['gain','harm_in','net','harm_out','empty','pure'],q['F'][ix,46:])),**{'p_'+l:s[ix] for l,s in scores.items()}))
 write('graphs.csv',rows);write('candidates.csv',candidates)
if __name__=='__main__': (choose if sys.argv[1]=='choose' else score)()
