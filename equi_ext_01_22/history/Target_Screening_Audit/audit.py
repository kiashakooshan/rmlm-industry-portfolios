"""Run with python -I audit.py INPUT_DIR NEW_OUTPUT_DIR. Never run with -O."""
import os,sys,tempfile,hashlib,io,zipfile,hmac,platform
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd,scipy,sklearn,joblib,networkx as nx
from scipy.stats import rankdata
if not __debug__:raise RuntimeError('Assertions required')
src=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir()
def save(df,name): df.to_csv(out/(name+'.csv'),index=False)
sha=lambda x:hashlib.sha256(x).hexdigest()
def check(z,f):
 lines=z.read(f).decode().splitlines()
 for line in lines:
  digest,key=line.split(None,1);assert sha(z.read(key))==digest,key
 print(f,len(lines),'verified')
def mat(z,path):return np.loadtxt(io.BytesIO(z.read(path)),delimiter=',',ndmin=2)
def csv(z,path):return pd.read_csv(io.BytesIO(z.read(path)))
def bit(z,path,d):
 x=mat(z,path);assert x.shape==(d,d) and np.isin(x,[0,1]).all() and not x.diagonal().any()
 return x.astype(bool)
def dag(a):return nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph))
def eq(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-12,equal_nan=True)
print(platform.python_version(),[(m.__name__,m.__version__) for m in (np,pd,scipy,sklearn,joblib,nx)])
pool={sha(f.read_bytes()):f for f in src.glob('EQUI_EXT*.zip') if any(t in f.name for t in ['Benchmark_II','Blind_Challenge_Evaluation','Target_and_Screening_Audit_Handoff'])}
inputs=[zipfile.ZipFile(pool[l.split()[0]]) for l in Path(__file__).with_name('INPUTS.sha256').read_text().splitlines()]
B,S,E,H=inputs
for z in inputs:print(Path(z.filename).name);check(z,'SHA256SUMS')
check(S,'pre_inference.sha256')
assert sha(S.read('SHA256SUMS'))==E.read('freeze_verified.sha256').decode().strip()
assert B.read('code/score.py')==E.read('code/score.py') and B.read('code/generate.py')==E.read('code/generate.py')
R=zipfile.ZipFile(io.BytesIO(B.read('S3ME-main.zip')))
assert R.comment==b'783246240841f7681850487e0d53c7f3f81a12e1'
for l in B.read('upstream.sha256').decode().splitlines():
 v,k=l.split();assert sha(R.read(k))==v
print('R',R.comment,'upstream hashes OK')
# Source-row topological propagation. Recompute longest path for EACH deleted edge.
def forward(w,x,add=False):
 y=x.copy()
 for i in range(len(w)):
  for j in np.flatnonzero(w[i]):
   p=y[:,i]*w[i,j];y[:,j]=y[:,j]+p if add else np.maximum(y[:,j],p)
 return y
def deletion(w):
 keep=np.zeros_like(w,bool);gaps=[]
 children=[list(np.flatnonzero(row)) for row in w]
 for u,v in zip(*np.nonzero(w)):
  dist=np.zeros(len(w));dist[u]=1
  for i in range(u,v):
   if not dist[i]:continue
   for j in children[i]:
    if j>v:break
    if i==u and j==v:continue
    dist[j]=max(dist[j],dist[i]*w[i,j])
  gaps.append((w[u,v]-dist[v])/max(w[u,v],dist[v]))
  keep[u,v]=gaps[-1]>1e-12
 return keep,np.array(gaps)
fixtures=[]
for t in [.125,.25,.5]:
 w=np.array([[0,.5,t],[0,0,.5],[0,0,0.]])
 z=np.array([[16.,1.,1.],[2.,4.,1.],[1.,1.,5.]])
 cut=w.copy();cut[0,2]=0
 a,b=forward(w,z),forward(cut,z)
 assert np.array_equal(a,b)==(t<=.25) and deletion(w)[0][0,2]==(t>.25)
 fixtures.append([t,.25,str(z.tolist()),str(a.tolist()),str(b.tolist()),t>.25])
save(pd.DataFrame(fixtures,columns=['direct','via','Z','X','X_deleted','essential']),'fixtures')
params=dict(reference=(240,1,.6,.9,0,0),small=(0,1,.6,.9,0,0),weak=(180,1,.12,.38,0,0),shocks=(180,.75,.6,.9,3,0),noisy=(160,1.6,.45,.85,2,.22),additive=(160,1.6,.18,.48,2,.22))
L=csv(B,'ledger.csv');assert L.id.nunique()==L.X_sha256.nunique()==len(L)==432
assert L.groupby('partition').size().eq(108).all()
pub=[]
for r in L[L.partition!='challenge'].itertuples():
 d,m=r.d,int(r.m);role=r.partition;s=r.scenario;add=s=='additive';path=f'{role}/{r.id}/'
 token=f'{role}/{s}/{d}/{m}/{int(r.rep)}'.encode()
 assert hmac.new(b'EQUIEXT/B2/20261215/independent/pcg64/v1',token,'sha256').hexdigest()==r.seed_hex
 g,wg,h,innov,noise,order=map(np.random.default_rng,np.random.SeedSequence(int(r.seed_hex,16)).spawn(6))
 n,alpha,lo,hi,q,sig=params[s];n=n or 3*d//4;assert n==r.n
 pairs=[(i,j) for i in range(d) for j in range(i+1,d)]
 w=np.zeros((d,d));ix=g.choice(len(pairs),d*m,replace=False)
 for idx,c in zip(ix,wg.uniform(lo,hi,d*m)):w[pairs[idx]]=c
 p=order.permutation(d);perm=lambda a:a[np.ix_(p,p)]
 y=bit(B,path+'truth.csv',d)
 assert sha(B.read(path+'truth.csv'))==r.truth_sha256 and dag(y) and np.array_equal(y,perm(w>0))
 z=1+innov.pareto(alpha,(n,d))
 for _ in range(q):
  js=h.choice(d,round(.3*d),replace=False);v=(1+h.pareto(alpha,(n,1)))*h.uniform(.4,.8,len(js))
  z[:,js]=z[:,js]+v if add else np.maximum(z[:,js],v)
 x=forward(w,z,add)
 if sig:x*=np.exp(noise.normal(0,sig,x.shape))
 assert sha(B.read(path+'X.csv'))==r.X_sha256
 np.testing.assert_allclose(x[:,p],mat(B,path+'X.csv'),rtol=2e-14,atol=0)
 mi=red=gap=amb=np.nan
 if not add:
  a,gaps=deletion(w);t=bit(B,path+'minimal.csv',d)
  assert sha(B.read(path+'minimal.csv'))==r.minimal_sha256 and np.array_equal(t,perm(a)) and (t<=y).all()
  w2=w*a
  for initial in (np.eye(d),z):np.testing.assert_allclose(forward(w,initial),forward(w2,initial),rtol=1e-12,atol=0)
  mi=t.sum();red=y.sum()-mi;gap=abs(gaps).min();amb=(abs(gaps)<=1e-12).sum()
 else:assert path+'minimal.csv' not in B.namelist()
 pub.append([r.id,role,s,d,m,y.sum(),mi,red,float(red>0) if not add else np.nan,gap,amb,np.maximum(y.sum(0)-10,0).sum(),(y.sum(0)>10).any()])
P=pd.DataFrame(pub,columns='id partition scenario d m generating minimal redundant affected min_relative_gap ambiguous excess_over_cap cap_binds_full'.split())
save(P,'public_graphs')
keys=['partition','scenario']
def totals(g):
 a=g[['generating','minimal','redundant','affected','ambiguous','excess_over_cap','cap_binds_full']].sum(min_count=1)
 a['graphs']=len(g);a['min_relative_gap']=g.min_relative_gap.min();return a
save(P.groupby(keys).apply(totals,include_groups=False).reset_index(),'target_counts')
print(P.groupby('scenario').apply(totals,include_groups=False).to_string())
print('public pass',len(P),P.redundant.sum(),P.affected.sum(),P.min_relative_gap.min())
# Only these hash-bound sources and this trusted fitted object are imported.
tmp=tempfile.TemporaryDirectory();pipe=zipfile.ZipFile(io.BytesIO(S.read('pipeline.zip')))
for f in ['pilot','decoder','controls','mechanism']:
 Path(tmp.name,f+'.py').write_bytes(pipe.read(f+'.py'))
sys.path.insert(0,tmp.name)
import pilot,decoder,controls,mechanism
model=joblib.load(io.BytesIO(zipfile.ZipFile(io.BytesIO(S.read('model.zip'))).read('models.joblib')))['context_HGB']
assert model[0] is None and model[2]==model[1].n_features_in_==44
print('HGB',model[1].get_params())
def score(f):return pilot.scores(f,{'context_HGB':model})['context_HGB']
def mask(a,k):
 i,j=np.triu_indices(len(a),1);v=np.maximum(a,a.T)[i,j];c=sorted(v,reverse=True)[k-1]
 b=np.maximum(a,a.T)>=c-1e-12;np.fill_diagonal(b,False)
 return b,c,int((v==c).sum()),int(((v<c)&(v>=c-1e-12)).sum())
# exact tie tests incl unrelated edge in cyclic group and improving tied search moves
from itertools import permutations
q=np.zeros((4,4));q[0,1]=q[1,0]=q[2,3]=.8
for p in permutations(range(4)):
 a=q[np.ix_(p,p)];assert pilot.mask_top(a,1).sum()==4 and not controls.direct(a,.3).any()
 z=np.ones((8,4));base=np.zeros((4,8));pred=np.ones((4,4,8))
 g,tie,_=decoder.solve(z,base,pred,pilot.mask_top(a,1),1)
 assert tie and not g.any()
q[0,1]=np.nextafter(.8,1.)
assert controls.direct(q,.3).sum()==2
print('tie tests 24 permutations OK; one ULP changes direct edge count 0 to 2')
D=csv(E,'tables/per_graph.csv');idx=csv(B,'challenge/index.csv')
assert len(D)==756 and not D.duplicated(['id','method']).any() and D.groupby('id').size().eq(7).all()
assert set(idx.id)==set(D.id) and len(idx)==108 and D.failure.eq(0).all() and D.acyclic.all()
assert D.minimal_f1.isna().equals(D.scenario.eq('additive'))
assert not any(f.endswith(('/truth.csv','/minimal.csv')) for f in E.namelist())
F=csv(E,'frozen_predictions_scored.csv').set_index(['id','method'])
O=csv(E,'challenge_graphs.csv').set_index(['id','gamma'])
checks=[];screens=[];tests=[]
# A single opaque ID per dimension for bounded solver / permutation spot checks.
spot=set(idx.groupby('d').id.min())
for u in idx.itertuples():
 i,d,n=u.id,u.d,u.n;path='challenge/'+i+'/X.csv';assert sha(B.read(path))==u.X_sha256
 X=mat(B,path);assert X.shape==(n,d)
 f=pilot.features(X);s=score(f);ranks=rankdata(X,axis=0);U=ranks/(n+1)
 cts=np.stack([(U[col>.85].sum(axis=0)+2)/((col>.85).sum()+4) for col in U.T])
 np.fill_diagonal(cts,0)
 cc=f[2].copy();np.fill_diagonal(cc,0);eq(cc,cts)
 v=n/(n+1-ranks);k=int((v>np.quantile(v,1-n**(-.3),axis=0)).any(1).sum())
 assert O.loc[(i,3),'k']==k
 masks={'all':~np.eye(d,dtype=bool),'R':bit(E,'runs/'+i+'/screen.csv',d)}
 for key,a in [('learned',s),('cts',cts)]:
  m,cut,exact,below=mask(a,5*d)
  assert np.array_equal(m,bit(S,'masks/'+key+'/'+i+'.csv',d)) and np.array_equal(m,pilot.mask_top(a,5*d))
  masks[key]=m;_,cut,exact,below=mask(s if key=='learned' else cc,5*d);checks.append([i,d,n,k,key,cut,exact,below,m.sum()//2-5*d])
 assert all(np.array_equal(m,m.T) for m in masks.values())
 if i in spot:
  p=np.random.default_rng(701+d).permutation(d);P=lambda a:a[p][:,p]
  fp=pilot.features(X[:,p]);sp=score(fp);mx=masks['learned'];a0=controls.direct(np.where(mx,s,0),.3)
  scaled=pilot.features(X*np.exp2(np.arange(d)%7-3))
  err=np.max(np.abs(fp[1]-P(f[1])))
  eq(scaled[1],f[1]);eq(score(scaled),s)
  def cond(X,s,m):
   a=controls.direct(np.where(m,s,0),.3)
   return controls.direct(mechanism.adjusted(s,m,*mechanism.evidence(X,a,m),'max',5.),.3)
  pm=pilot.mask_top(sp,5*d);c=cond(X,s,mx);cp=cond(X[:,p],sp,pm)
  for key,mp in [('cts',pilot.mask_top(fp[2],5*d)),('learned',pm)]:
   g,t,_=decoder.solve(*decoder.prep(X),masks[key],1)
   gp,tp,_=decoder.solve(*decoder.prep(X[:,p]),mp,1)
   for name,b in [(key+'_decoder',g),('direct_masked',a0),('conditional_max',c),('direct_full',controls.direct(s,.3))]:
    assert np.array_equal(b,bit(S,f'predictions/{name}/{i}.csv',d))
   tests.append([i,key,d,err,np.max(abs(sp-P(s))),np.array_equal(P(masks[key]),mp),np.array_equal(P(a0),controls.direct(np.where(pm,sp,0),.3)),np.array_equal(P(c),cp),np.array_equal(P(g),gp),t,tp])
 for r in D[D.id==i].itertuples():
  name=r.method;official=name.startswith('R')
  b=bit(E if official else S,('runs/'+i+'/dag'+name[1:]+'.csv') if official else f'predictions/{name}/{i}.csv',d)
  ref=O.loc[(i,int(name[1:]))] if official else F.loc[(i,name)]
  key='R' if official else {'cts_decoder':'cts','direct_full':'all'}.get(name,'learned')
  m=masks[key];assert key==r.screen and dag(b) and (b<=m).all() and m.sum()==2*r.candidates
  if official or name.endswith('_decoder'):assert b.sum(0).max()<=10
  T,A,Ht=r.truth,int(b.sum()),r.screen_hits
  assert (d,n)==(r.d,r.n) and T==d*r.m==r.tp+r.fn and A==r.estimated==r.tp+r.fp
  assert r.empty==int(A==0) and Ht==r.dropped+r.reversed+r.tp==T-r.screen_miss and r.fp==r.reversed+r.extra
  assert 0<=r.tp<=Ht<=min(T,r.candidates) and r.shd==T-r.tp+r.extra
  eq([r.precision,r.recall,r.directed_f1,r.screen_recall],[r.tp/max(A,1),r.tp/T,2*r.tp/(A+T),Ht/T])
  for col in ['precision','recall','shd','directed_f1','minimal_f1']:eq(ref[col],getattr(r,col))
  if name in ['learned_decoder','cts_decoder']:
   ceiling=2*Ht/(T+Ht);loss=ceiling-r.directed_f1;assert loss>=-1e-12
   # exact nonnegative split of remaining gap
   missed=2*T*(Ht-r.tp)/((T+Ht)*(T+A));extra=2*Ht*r.fp/((T+Ht)*(T+A))
   eq(loss,missed+extra)
   screens.append([i,name,r.scenario,d,r.m,r.rep,T,r.candidates,Ht/T,r.directed_f1,ceiling,1-ceiling,loss,missed,extra,r.dropped,r.reversed,r.extra])
C=pd.DataFrame(checks,columns='id d n k screen cutoff exact_at_cut below_in_band excess'.split());save(C,'mask_checks')
print(C.groupby('screen').agg({'excess':['sum','max',lambda x:(x>0).sum()],'below_in_band':'sum'}),'k=n',sum(C.k==C.n)//2)
V=pd.DataFrame(tests,columns='id screen d feature_error score_error mask_equal direct_masked_equal conditional_equal solver_equal tie tie_perm'.split());save(V,'spot');print(V.to_string(index=False))
A=pd.DataFrame(screens,columns='id method scenario d m rep truth candidates screen_recall directed_f1 oracle_mask_ceiling screening_loss remaining_loss missed_component fp_component dropped reversed extra'.split())
def compare(df,file,keys):
 x=df.set_index(keys).sort_index();y=csv(H,file+'.csv').set_index(keys).sort_index()
 assert x.index.equals(y.index)
 for c in y.columns:
  if y[c].dtype=='object':assert x[c].equals(y[c])
  else:eq(x[c],y[c])
 print(file,'matched',len(y));save(df,file)
compare(A,'screening_per_graph',['id','method'])
avg=A.groupby('method').mean(numeric_only=True).reset_index()
compare(avg,'screening_summary',['method']);print(avg.to_string(index=False))
# Integer feasibility only. Never reconstruct hidden labels.
feas=[]
for i,t in D.dropna(subset=['minimal_f1']).groupby('id'):
 T=t.truth.iloc[0];counts=np.arange(1,T+1);possible=np.ones(T,bool)
 for r in t.itertuples():
  z=r.minimal_f1*(counts+r.estimated)/2
  possible&=(abs(z-z.round())<1e-9)&(z.round()<=np.minimum(counts,r.tp))&(r.tp-z.round()<=T-counts)
 assert possible.any()
 feas.append([i,possible.sum(),counts[possible].min(),counts[possible].max()])
save(pd.DataFrame(feas,columns=['id','feasible_counts','lower','upper']),'count_feasibility')
print('consistent common minimal counts',len(feas),'nonunique',sum(f[1]>1 for f in feas))
summ=[];pairs=[];gen=np.random.default_rng(20261216)
for label,dat in [('all',D),('non_additive',D[D.scenario!='additive']),('clean_no_latent',D[D.scenario.isin(['small','weak','reference'])])]:
 for name,t in dat.groupby('method'):
  summ.append([label,name,len(t),(2*t.tp/(t.estimated+t.truth)).mean(),t.minimal_f1.count(),t.minimal_f1.mean()])
 for metric in ['directed_f1','minimal_f1']:
  for a,b in [('learned_decoder','cts_decoder'),('conditional_max','R3'),('conditional_max','R10'),('conditional_max','direct_masked')]:
   cols=['scenario','d','m','id'];x=dat.set_index(cols+['method'])[metric].unstack().sort_index()
   diff=(x[a]-x[b]).dropna().to_numpy();cells=diff.reshape(-1,3)
   assert dat.dropna(subset=[metric]).groupby(['scenario','d','m']).size().eq(21).all()
   # preserve the specified RNG stream over all cells and comparisons
   ix=gen.integers(0,3,(len(cells),10000,3))
   sample=cells[np.arange(len(cells))[:,None,None],ix].mean(axis=(0,2))
   pairs.append([label,metric,a,b,len(diff),diff.mean(),diff.std(ddof=1),*np.percentile(sample,[2.5,97.5]),sum(diff>1e-12),sum(abs(diff)<=1e-12),sum(diff< -1e-12)])
compare(pd.DataFrame(summ,columns='subset method n macro_generating_f1 minimal_n macro_minimal_f1'.split()),'target_summary',['subset','method'])
compare(pd.DataFrame(pairs,columns='subset metric a b n mean_delta paired_sd ci_lo ci_hi wins ties losses'.split()),'paired_diagnostics',['subset','metric','a','b'])
save(D[D.method.isin(['cts_decoder','learned_decoder'])].groupby('method')[['truth','screen_hits','tp','dropped','reversed','extra']].sum().reset_index(),'flow')
print('PASS 756 DAGs, 216 submitted masks + 108 R masks; no raw challenge truth. No R run or training.')
tmp.cleanup()
# No model edits. Internal split counts indicate use, not dependence of performance.
from collections import Counter
splits=Counter(int(n['feature_idx']) for stage in model[1]._predictors for tree in stage for n in tree.nodes if not n['is_leaf'])
save(pd.DataFrame(sorted(splits.items()),columns=['index','internal_splits']),'feature_use')
print('log n/d/k splits', [splits[j] for j in (23,24,25)])
assert all(a==1 for _,a,_,_ in feas)
M=D.merge(pd.DataFrame([(i,v) for i,_,v,_ in feas],columns=['id','implied_min_size']),on='id')
M['implied_min_tp']=np.rint(M.minimal_f1*(M.estimated+M.implied_min_size)/2).astype(int)
M['recomputed_min_f1']=2*M.implied_min_tp/(M.estimated+M.implied_min_size)
eq(M.minimal_f1,M.recomputed_min_f1)
M['implied_redundant']=M.truth-M.implied_min_size
save(M[['id','scenario','method','truth','estimated','implied_min_size','implied_redundant','implied_min_tp','minimal_f1','recomputed_min_f1']],'implied_counts')
print('implied reductions by scenario',M.drop_duplicates('id').groupby('scenario').implied_redundant.sum().to_dict())
print('ALL CHECKS COMPLETED')
