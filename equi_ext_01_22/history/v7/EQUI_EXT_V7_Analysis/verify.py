"""Recompute archived metrics and paired design checks from frozen matrices."""
from pathlib import Path
import numpy as np,pandas as pd,io,zipfile,sys,hashlib,json
from sklearn.metrics import average_precision_score
from graphlib import TopologicalSorter
out=Path(__file__).resolve().parent
sha=lambda v:hashlib.sha256(v).hexdigest()
z=zipfile.ZipFile(sys.argv[1])
assert sha(z.read('SHA256SUMS'))=='3cf45e2666e30fd2f8859c8c775f5c6080f42e83edae1f4a16b6e6e526b9a61c'
checks={}
for name in ['PACKAGE.sha256','SHA256SUMS','frozen_primary/SHA256SUMS','panel.sha256','predictions/SHA256SUMS']:
    lines=z.read(name).decode().splitlines()
    for line in lines:
        digest,f=line.split(maxsplit=1)
        assert sha(z.read(str(Path(name).parent/f)))==digest, f
    checks[name]=len(lines)
print(checks,flush=True)
ledger=pd.read_csv(z.open('panel/ledger.csv'))
raw=pd.read_csv(z.open('scores/per_input.csv')).set_index(['id','model','decoder','target'])
assert len(ledger)==192 and ledger.base.nunique()==24 and ledger.id.is_unique and len(raw)==5632 and raw.index.is_unique
def npz(f):return np.load(io.BytesIO(z.read(f)),allow_pickle=False)
scr=npz('predictions/scores_masks.npz')
dag=npz('predictions/predictions.npz')
models=['hgb']+[f'{m}_{s}' for m in ['gnn','mlp'] for s in range(42,47)]
assert len(scr.files)==len(dag.files)==4224
counts=dict(dags=0,rows=0,scores_matched=0,masks_matched=0,dags_matched=0)
for base,block in ledger.groupby('base'):
    g=npz('panel/targets/'+base+'.npz')
    large=block.query("n==2048 and mode=='original'").iloc[0].id
    def x(i):return np.loadtxt(z.open(f'panel/inputs/{i}.csv'),delimiter=',')
    full=x(large)
    for n,sub in block.groupby('n'):
        ids=sub.set_index('mode').id
        i,j=ids['original'],ids['rescaled']
        assert np.array_equal(x(i),full[:n]) and np.array_equal(x(j),full[:n]*g['scale'])
        for m in models:
            for src,suffix,name in [(scr,'score','scores_matched'),(scr,'mask','masks_matched'),(dag,'direct','dags_matched'),(dag,'conditional','dags_matched')]:
                assert np.array_equal(src[f'{i}__{m}__{suffix}'],src[f'{j}__{m}__{suffix}'])
                counts[name]+=1
            for ident in [i,j]:
                s=scr[f'{ident}__{m}__score'];mask=scr[f'{ident}__{m}__mask'].astype(bool)
                assert np.isfinite(s).all() and np.array_equal(mask,mask.T) and not mask.diagonal().any()
                for dec in ('direct','conditional'):
                    pred=dag[f'{ident}__{m}__{dec}']
                    assert np.isin(pred,[0,1]).all()
                    a=pred.astype(bool)
                    assert not (a&~mask).any()
                    list(TopologicalSorter({k:set(np.flatnonzero(a[:,k])) for k in range(len(a))}).static_order())
                    counts['dags']+=1
                    for key,label in [('truth','generating'),('minimal','minimal')]:
                        if key not in g:continue
                        y=g[key].astype(bool)
                        r=raw.loc[(ident,m,dec,label)]
                        tp=int((a&y).sum());fp=int(a.sum()-tp);fn=int(y.sum()-tp)
                        off=~np.eye(len(y),dtype=bool)
                        vals=dict(tp=tp,fp=fp,fn=fn,edges=a.sum(),precision=tp/max(1,a.sum()),recall=tp/y.sum(),f1=2*tp/(a.sum()+y.sum()),shd=fp+fn-int((a.T&y).sum()),ap=average_precision_score(y[off],s[off]),screen_recall=(mask&y).sum()/y.sum())
                        assert all(abs(r[k]-v)<1e-12 for k,v in vals.items())
                        counts['rows']+=1
print(counts,flush=True)
df=raw.reset_index().query("mode=='original' and target=='minimal' and decoder=='conditional'").copy()
df.groupby(['model','n'])[['f1','ap','screen_recall','precision','recall','tp','fp','fn','edges','shd']].mean().to_csv(out/'seed_metrics.csv')
gn=df.query("model in ['gnn_44','gnn_45','gnn_46']")
summ=gn.groupby('n')[['f1','ap','precision','recall','tp','fp','fn','edges','shd']].mean()
summ.to_csv(out/'primary.csv')
p=gn.pivot_table(index=['d','topology','base'],columns='n',values='f1')
p['delta']=p[2048]-p[240];p.to_csv(out/'roots.csv')
# Enumerate the finite support of the stratified graph bootstrap. Two roots in each of four cells.
import itertools
groups=[q.delta.to_numpy() for _,q in p.groupby(level=[0,1])]
assert len(groups)==4 and all(len(v)==2 for v in groups)
boot=np.array([sum(v[i]+v[j] for v,(i,j) in zip(groups,draw))/8 for draw in itertools.product(list(itertools.product([0,1],repeat=2)),repeat=4)])
record=dict(archive_sha256=sha(Path(sys.argv[1]).read_bytes()),manifest_counts=checks,checks=counts,delta=p.delta.mean(),all_negative=bool((p.delta<0).all()),exact_bootstrap_linear_quantiles=np.quantile(boot,[.025,.975]).tolist(),support=len(boot))
print(summ.to_string(),record,flush=True)
(out/'verification.json').write_text(json.dumps(record,indent=2))
