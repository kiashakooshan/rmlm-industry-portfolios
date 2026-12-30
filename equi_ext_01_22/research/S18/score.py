from experiment import *
def local(q,a,pred):
 groups=defaultdict(list)
 for h,(_,j) in enumerate(a['edges']):groups[j].append(h)
 for j,H in groups.items():
  ix=a['ix'];t=q['y'][[ix[h] for h in H]]
  order=sorted(H,key=lambda h:(-a['s0'][h],a['codes'][h]))
  # Score the pool without using labels. Cache at most four possible rivals.
  pairs=[(h,g) for h in H for g in order[:4] if h!=g]
  X=[modified(q,ix[h],ix[g]) for h,g in pairs]
  rival={pair:(s,row[46]) for pair,s,row in zip(pairs,pred(X),X)}
  r=dict(j=j,p_first=a['s'][a['idx'][j]],first_true=int(q['y'][a['idx'][j]]),candidates=len(H),positives=int(t.sum()),mixed=int(t.any() and not t.all()))
  def best(w):return min(H,key=lambda h:(-w[h],a['codes'][h]))
  cand={'static':best(a['s0']),'hard':best(a['s1']),'adapt':best(blend(a,a['p'])),'half':best(blend(a,.5))}
  for name,h in cand.items():r['pick_'+name]=a['edges'][h][0];r['hit_'+name]=int(q['y'][ix[h]])
  rr=[]
  for h,g in itertools.combinations(H,2):
   def vector(v):
    return np.array([[a['s0'][v],q['F'][ix[v],46]],[a['s1'][v],a['updated'][v][46]]]+[rival[v,l] for l in others])
   others=[l for l in order if l not in (h,g)][:2]
   diff=vector(h)-vector(g)
   if q['y'][ix[h]]==q['y'][ix[g]]:continue
   if q['y'][ix[g]]:diff=-diff
   p=r['p_first'];u=diff[0];v=diff[1]
   means={'static':u,'hard':v,'adapt':(1-p)*u+p*v,'multi':p*v+(1-p)*np.delete(diff,1,axis=0).mean(0),'half':(u+v)/2}
   rec={'alternative':int(bool(others))}
   for col,tag in enumerate(['lr','gain']):
    for name,val in means.items():rec[tag+'_'+name]=float(val[col]>1e-12)+.5*float(abs(val[col])<=1e-12)
    rec[tag+'_flip']=int(u[col]*v[col]<0)
    rec[tag+'_stable']=int((diff[:,col]>1e-12).all() or (diff[:,col]<-1e-12).all())
    rec[tag+'_stable_correct']=int((diff[:,col]>1e-12).all())
   rr.append(rec)
  r['pairs']=len(rr)
  assert len(rr)==t.sum()*(len(t)-t.sum())
  for key in ['alternative']+[x+'_'+y for x in ('lr','gain') for y in ('static','hard','adapt','multi','half','flip','stable','stable_correct')]:
   r[key]=np.mean([w[key] for w in rr]) if rr else ''
  yield r
def score():
 ct=json.loads((out/'choices.json').read_text());pred=fit(cache(0))
 rows=[];dest=[];options=[];decisions=[]
 for q in cache(1):
  a=first(q,pred);m=q['meta'];d=m['d'];n=str(m['n']);T=q['T'];meta={k:m[k] for k in ['id','d','n','m','rep']}
  for r in local(q,a,pred):dest.append(dict(**meta,**r))
  scores=methods(a,ct);seqs={l:path(a,s) for l,s in scores.items()}
  budget=min([d//8]+[len(seq) for seq in seqs.values()])
  def save(label,B):
   assert (B<=q['mask']).all() and B.sum(0).max()<=10;reach(B)
   delta=B&~q['A']
   if label!='pen':
    assert (q['A']<=B).all() and (delta.sum(0)<=2).all()
   rows.append(dict(**meta,method=label,**metrics(T,B),fp=int((B&~T).sum()),first=int((a['A']&~q['A']).sum()),second=int((B&~a['A']).sum()) if label not in ('base','pen') else 0,hits=int((B&~a['A']&T).sum()) if label not in ('base','pen') else 0,budget=budget))
  for l,B in [('base',q['A']),('pen',q['ref']),('one',a['A'])]:save(l,B)
  for h,(i,j) in enumerate(a['edges']):
   f=a['idx'][j]
   options.append(dict(**meta,i=i,j=j,first_i=q['edges'][f][0],firstp=a['p'][h],first_true=int(q['y'][f]),truth=int(T[i,j]),g0=q['F'][a['ix'][h],46],g1=a['updated'][h][46],h0=q['F'][a['ix'][h],47],h1=a['updated'][h][47],**{l:s[h] for l,s in scores.items()}))
  for l,s in scores.items():
   seq=seqs[l]
   for tag,cut in [('eq',None),('op',ct['cuts'][l+n]),('fixed',.5)]:
    k=budget if cut is None else sum(s[seq]>=cut)
    B=apply(a,seq,k);assert np.array_equal(B,propose(a,s,-1 if cut is None else cut,budget if cut is None else None))
    save(tag+'_'+l,B)
    for h in seq[:k]:
     i,j=a['edges'][h];decisions.append(dict(id=m['id'],method=tag+'_'+l,i=i,j=j,hit=int(T[i,j]),first_true=int(q['y'][a['idx'][j]])))
 write('graphs.csv',rows);write('destinations.csv',dest);write('options.csv',options);write('second.csv',decisions)
if __name__=='__main__':score()
