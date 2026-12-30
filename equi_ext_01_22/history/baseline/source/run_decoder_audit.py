"""Public, consumed-panel diagnostic only. No training or fresh/locked data.
Runs 12 exact-budget screens and one unrestricted-mask decoder control.
The archived feature extractor and decoder are imported without edits.
"""
import argparse, hashlib, io, json, time, zipfile, traceback
from pathlib import Path
import joblib, networkx as nx, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from pilot import features, scores
from decoder import prep, solve, metric
ROOT=Path(__file__).resolve().parent

def exact_mask(s,x,B):
    d=x.shape[1]; i,j=np.triu_indices(d,1); v=np.maximum(s,s.T)[i,j]
    if not np.isfinite(v).all() or not 0<B<=len(v): raise ValueError('invalid score or budget')
    h=[hashlib.sha256(np.asarray(x[:,c],dtype='<f8').tobytes()).digest() for c in range(d)]
    if len(set(h))!=d: raise ValueError('identical column hashes')
    keys=[hashlib.sha256(b'EQUI73'+b'\x00'+b''.join(sorted((h[a],h[b])))).digest() for a,b in zip(i,j)]
    if len(set(keys))!=len(keys): raise ValueError('priority collision')
    cut=np.partition(v,-B)[-B]; hi=np.flatnonzero(v>cut+1e-12); mid=np.flatnonzero((v>=cut-1e-12)&(v<=cut+1e-12))
    sel=np.r_[hi,sorted(mid,key=lambda k:keys[k])[:B-len(hi)]].astype(int)
    assert len(sel)==B and len(np.unique(sel))==B
    m=np.zeros((d,d),bool);m[i[sel],j[sel]]=True;return m|m.T

def fixed(x):
    n,d=x.shape;r=rankdata(x,axis=0);out={}
    for name,v in [('rank',r/(n+1)),('log_pareto',np.log(n/(n+1-r)))]:
        v=v-v.mean(0); v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12); c=v.T@v
        p=np.linalg.inv(c+.1*np.eye(d));p=-p/np.sqrt(np.diag(p)[:,None]*np.diag(p)[None,:])
        for stat,s in [('marginal',c),('partial',p)]:
            for sign,t in [('signed',s),('absolute',abs(s))]:out[f'{name}_{stat}_{sign}']=t
    return out

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--data',default=str(ROOT.parent/'public_clean_panel.zip'));pa.add_argument('--out',required=True);pa.add_argument('--split',choices=['development','validation','both'],default='both');pa.add_argument('--limit',type=int);pa.add_argument('--dimensions',nargs='+',type=int,default=[20,50,100]);args=pa.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);rows=[];receipts=[]
    models=joblib.load(ROOT/'models.joblib')
    with zipfile.ZipFile(args.data) as z:
        ledger=pd.read_csv(io.BytesIO(z.read('ledger.csv')))
        assert len(ledger)==108 and set(ledger.partition)=={'development','validation'} and set(ledger.scenario)=={'reference','small','weak'}
        selected=ledger[ledger.d.isin(args.dimensions) & (ledger.partition.isin(['development','validation']) if args.split=='both' else ledger.partition.eq(args.split))]
        if args.limit is not None:selected=selected.head(args.limit)
        for row in selected.itertuples():
            prefix=f'{row.partition}/{row.id}/'
            def load(name,dtype=float):
                b=z.read(prefix+name+'.csv');h=hashlib.sha256(b).hexdigest();assert h==getattr(row,name+'_sha256'),prefix+name
                return np.loadtxt(io.BytesIO(b),delimiter=',',ndmin=2).astype(dtype)
            x=load('X');d=x.shape[1];assert x.shape==(row.n,row.d) and np.isfinite(x).all()
            t=time.perf_counter();s=scores(features(x),models);ss=fixed(x);ss.update(HGB=s['context_HGB'],LR=s['context_LR'],CTS=s['CTS'],pooled_partial=s['partial']);ft=time.perf_counter()-t
            masks={k:exact_mask(v,x,5*d) for k,v in ss.items()};masks['all_pairs']=~np.eye(d,dtype=bool)
            t=time.perf_counter();zp,bp,pp=prep(x);pt=time.perf_counter()-t
            preds={};local=[]
            for name,mask in masks.items():
                t=time.perf_counter();status='ok';err='';tie=False;obj=np.nan
                try:
                    a,tie,obj=solve(zp,bp,pp,mask,1,None,0)
                    assert nx.is_directed_acyclic_graph(nx.from_numpy_array(a,create_using=nx.DiGraph)) and not a.diagonal().any() and np.all(a<=mask) and a.sum(0).max()<=10
                    status='ambiguous_move_stop' if tie else ('valid_empty' if not a.any() else 'ok')
                except Exception as e:
                    status='runtime_or_integrity_failure';err=repr(e);a=np.zeros((d,d),bool)
                elapsed=time.perf_counter()-t;preds[f'{name}__mask']=mask;preds[f'{name}__dag']=a
                local.append((name,mask,a,status,err,tie,obj,elapsed))
            # Save observations-only predictions before loading either truth matrix.
            fn=out/f'{row.id}.npz';np.savez_compressed(fn,**preds);receipts.append((hashlib.sha256(fn.read_bytes()).hexdigest(),fn.name))
            y=load('truth',bool);m=load('minimal',bool)
            for name,mask,a,status,err,tie,obj,elapsed in local:
                H=int((m&mask).sum());T=int(m.sum());cap=int(np.minimum((m&mask).sum(0),10).sum());v=metric(m,a);gen=metric(y,a)
                rows.append(dict(id=row.id,split=row.partition,scenario=row.scenario,d=d,n=row.n,m=row.m,method=name,budget=int(mask.sum()//2),screen_recall=H/T,ceiling=2*H/(T+H),capped_ceiling=2*cap/(T+cap),generating_f1=gen['f1'],status=status,error=err,tie=tie,objective=obj,feature_bundle_seconds=ft,prep_seconds=pt,decoder_seconds=elapsed,**v))
            pd.DataFrame(rows).to_csv(out/'per_graph.csv',index=False)
            (out/'PREDICTIONS.sha256').write_text(''.join(f'{h}  {n}\n' for h,n in receipts));print(row.partition,row.id,d,flush=True)
    df=pd.DataFrame(rows);assert len(df)==len(selected)*13
    cols=['f1','generating_f1','screen_recall','capped_ceiling','precision','recall','shd','edges','decoder_seconds','budget']
    df.groupby(['split','method'])[cols].mean().to_csv(out/'summary.csv');df.groupby(['split','m','method'])[cols].mean().to_csv(out/'by_density.csv')
    df.groupby(['split','method','status']).size().rename('count').to_csv(out/'failure_counts.csv')
    contrasts=[]
    for (split,),g in df.groupby(['split']):
        w=g.pivot(index=['id','scenario','d','m'],columns='method',values='f1').reset_index()
        for a,b in [('HGB','log_pareto_partial_signed'),('LR','log_pareto_partial_signed'),('HGB','LR'),('HGB','CTS'),('HGB','all_pairs'),('LR','all_pairs')]:
            q=w[a]-w[b];contrasts.append(dict(split=split,a=a,b=b,n=len(q),delta=q.mean(),wins=int((q>1e-12).sum()),ties=int((abs(q)<=1e-12).sum()),losses=int((q<-1e-12).sum())))
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    print(df.groupby(['split','method']).f1.mean().to_string(),flush=True)
if __name__=='__main__':main()
