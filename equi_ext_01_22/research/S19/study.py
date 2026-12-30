from prepare import *
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.simplefilter('error',ConvergenceWarning)
def fit(L,kind,full):
 xx=[];yy=[];ww=[]
 k=({'pairs':(56,62),'child':(18,28)})[kind][int(full)]
 for q in L:
  if kind=='pairs':
   x=q[kind][:,:k];y=np.array([q['T'][i,j] for i,j in q['ind']])
  else:
   keep=[r['kind']!='internal_or_mixed' for r in q['status']]
   x=q[kind][keep,:k];y=np.array([r['kind']=='outside' for r in q['status']])[keep]
  if len(y):xx.append(x);yy.append(y);ww.append(np.full(len(y),1/len(y)))
 x=np.vstack(xx);y=np.concatenate(yy);w=np.concatenate(ww);w/=w.mean()
 sc=StandardScaler().fit(x,sample_weight=w)
 lr=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(sc.transform(x),y,sample_weight=w)
 assert lr.n_iter_[0]<2000
 def prob(q):return lr.predict_proba(sc.transform(q[kind][:,:k]))[:,1]
 return prob
def budget(q,prob):
 d=q['meta']['d'];S=np.full((d,d),-1.)
 for (i,j),v in zip(q['ind'],prob):S[i,j]=v
 B=exact_mask(S,q['X'],d)
 assert (B<=q['R']).all() and B.sum()==2*d
 return B
def evaluate(q):
 meta=q['meta'];d=meta['d'];X=q['X'];T=q['T'];M=q['M'];R=q['R'];K=q['K']
 rand=np.random.default_rng(np.random.SeedSequence([190628,*map(int,meta['id'].split('_'))])).random(len(q['ind'])//2)
 rng=np.full((d,d),-1.);rng[np.triu(R,1)]=rand;RC=exact_mask(rng,X,d)
 assert (RC<=R).all()
 arms={'hgb':K&~M,'random':RC,**{name:budget(q,q[name]) for name in ['control','full']}}
 rows=[];front=[];pre=prep(X)
 for name,B in arms.items():
  F=M|B;assert F.sum()==10*d and (B<=R).all() and B.sum()==2*d
  A,tie,_=solve(*pre,F,1)
  assert (A<=F).all() and A.sum(0).max()<=10;reach(A)
  rows.append(dict(**meta,method=name,**metrics(T,A),tie=int(tie),truth=T.sum(),base_tp=(q['A']&T).sum(),base_pred=q['A'].sum(),mask_recall=(F&T).sum()/T.sum(),initial_hits=(M&T).sum(),reserve_hits=(B&T).sum(),frontier_hits=(R&T).sum(),reserve_kept=(A&B).sum(),reserve_tp=(A&B&T).sum(),overlap=(B&K).sum()//2))
 for k,(i,j) in enumerate(q['ind']):
  front.append(dict(id=meta['id'],i=i,j=j,hgb_score=q['H'][i,j],control_score=q['control'][k],full_score=q['full'][k],truth=int(T[i,j]),**{name:int(B[i,j]) for name,B in arms.items()}))
 nodes=[dict(**meta,**r,hgb_score=q['child'][j,6],control_score=q['child_control'][j],full_score=q['child_full'][j]) for j,r in enumerate(q['status'])]
 return rows,nodes,front
if __name__=='__main__':
 L=cache()
 for fold in range(4):
  tr=[q for q in L if q['meta']['rep']%4!=fold]
  va=[q for q in L if q['meta']['rep']%4==fold]
  assert len(tr)==72 and len(va)==24
  for key in ['pairs','child']:
   for full,name in enumerate(['control','full']):
    fn=fit(tr,key,full)
    for q in va:q[('child_' if key=='child' else '')+name]=fn(q)
 with ProcessPoolExecutor(max_workers=4) as p:result=list(p.map(evaluate,L))
 for i,name in enumerate(['graphs','nodes','frontier']):
  write(name+'.csv',[r for group in result for r in group[i]])
