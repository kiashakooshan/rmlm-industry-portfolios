from core import *
import pickle,json
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.simplefilter('error', ConvergenceWarning)
static=list(range(46))
g=[46];a=list(range(47,53));p=list(range(53,59));e=list(range(59,65))
cols={'raw44':static[:44],'s':static,'sg':static+g,'se':static+e,'sa':static+a,'sge':static+g+e,'sga':static+g+a,'sgea':static+g+e+a,'sgp':static+g+p}
def cache(split):
 with open(out/('cache%d'%split),'rb') as file:return pickle.load(file)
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
def results(q,name,A,s=None):
 m=q['meta'];T=q['T']
 assert (A<=q['mask']).all() and A.sum(0).max()<=10
 reach(A)
 x=dict(id=m['id'],d=m['d'],n=m['n'],m=m['m'],rep=m['rep'],method=name,**metrics(T,A),added=(A&~q['A']).sum(),removed=(q['A']&~A).sum(),hits=(T&A&~q['A']).sum())
 if s is not None:x.update(dict(zip(['mixed','top','auc'],ranking(q,s))))
 else:x.update(dict(mixed='',top='',auc=''))
 return x
def choose():
 L=cache(0);ctrl={};rows=[]
 for n in (0,64,192):
  group=[q for q in L if not n or q['meta']['n']==n];vals=[]
  for h in range(11):
   v=np.mean([metrics(q['T'],q['restart'][h][0])['f1'] for q in group])
   rows.append(dict(n=n,h=h,mean_F1=v,ambiguous=sum(q['restart'][h][1] for q in group)))
   vals.append((v,h))
  ctrl[str(n)]=max(vals)[1]
 write('train_restart.csv',rows)
 pred=[dict(gain=q['F'][:,46]) for q in L]
 for k in range(4):
  tr=[q for q in L if q['meta']['rep']%4!=k]
  for name,c in cols.items():
   pr=fit(tr,c)
   for i,q in enumerate(L):
    if q['meta']['rep']%4==k:pred[i][name]=pr(q)
 grid=list(np.arange(21)/20)+[2.]
 cuts={};gr=[]
 for n in [64,192]:
  ids=[i for i,q in enumerate(L) if q['meta']['n']==n]
  for name in ['gain',*cols]:
   scores=[]
   for threshold in grid:
    val=np.mean([metrics(L[i]['T'],propose(L[i],pred[i][name],threshold))['f1'] for i in ids])
    scores.append((val,threshold))
    gr.append(dict(n=n,model=name,threshold=threshold,f1=val))
   cuts[name+str(n)]=max(scores)[1]
 write('train_grid.csv',gr)
 (out/'choices.json').write_text(json.dumps(dict(restart=ctrl,cuts=cuts),indent=2))
 print('locked',ctrl,cuts,flush=True)
def score():
 ct=json.loads((out/'choices.json').read_text())
 L=cache(0);Y=cache(1);data=[];rows=[]
 models={s:fit(L,c) for s,c in cols.items()}
 for q in Y:
  meta=q['meta'];n=str(meta['n'])
  scores={'gain':q['F'][:,46],'frozen':q['F'][:,44],**{s:model(q) for s,model in models.items()}}
  data.append(results(q,'base',q['A']))
  for label,h in [('global',ct['restart']['0']),('by_n',ct['restart'][n])]:
   data.append(results(q,label,q['restart'][h][0]))
  limit=min([meta['d']//4]+[int((propose(q,s,-1)&~q['A']).sum()) for s in scores.values()])
  for label,s in scores.items():
   data.append(results(q,label,propose(q,s,.5),s))
   A=propose(q,s,-1,limit)
   assert int((A&~q['A']).sum())==limit
   data.append(results(q,'equal_'+label,A))
   if label!='frozen':data.append(results(q,'tuned_'+label,propose(q,s,ct['cuts'][label+n])))
 write('evaluation.csv',data)
 print('graph controls',len(data),flush=True)
 for mask in range(64):
  c=cols['sg']+[a[i] for i in range(6) if mask>>i&1]
  predict=fit(L,c)
  for q in Y:
   v=predict(q);rows.append(results(q,mask,propose(q,v,.5),v))
 write('subsets.csv',rows)
if __name__=='__main__': (choose if sys.argv[1]=='choose' else score)()
