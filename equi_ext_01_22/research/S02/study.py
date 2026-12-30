"""Independent toy study. Python 3.10+, numpy. Run: python study.py
Nothing is loaded from any EQUI-EXT partition. No tuning or model export.
"""
from pathlib import Path
import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[k]="1"
import numpy as np
import csv, sys
ROOT=Path(__file__).resolve().parent
W=np.array([[0,0],[0,1],[1,0],[1,1]])  # D, M
K=8
STEPS=240
WARM=60
REPS=24
def panel(rng,g,n,d,m):
    assert g%4==0 and d>.8*m  # if both are present, direct edge essential
    z=rng.permutation(np.tile(W,(g//4,1)))
    A,B0,C0=rng.pareto(1,(3,g,n))+1
    B=np.maximum(B0,.8*A)
    C=np.maximum(C0,np.maximum(d*z[:,0,None]*A,m*z[:,1,None]*B))
    def corr(X,Y):
        x=np.log(X);x-=x.mean(1,keepdims=True)
        y=np.log(Y);y-=y.mean(1,keepdims=True)
        return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
    ratios=np.stack([(C/A).min(1),(C/B).min(1)],1)
    x=np.column_stack([np.log(ratios),corr(A,C),corr(B,C),corr(A,B)])
    return x,z,ratios
def init(rng):
    return [rng.normal(size=(5,12))/np.sqrt(5),np.zeros(12),
            rng.normal(size=(12,2))/np.sqrt(12),np.zeros(2)]
def predict(x,w):
    h=np.tanh(x@w[0]+w[1])
    return h,1/(1+np.exp(-np.clip(h@w[2]+w[3],-35,35)))
def posterior(p,y,hard=False):
    mass=np.prod(np.where(W[None,:,:],p[:,None,:],1-p[:,None,:]),2)
    mass*=W.max(1)==y[:,None]
    if hard:
        return W[mass.argmax(1)].astype(float)
    return (mass/mass.sum(1,keepdims=True))@W
def train(x,z,r,w0,mode,order):
    w=[a.copy() for a in w0]; v=[np.zeros_like(a) for a in w];s=[a.copy() for a in v]
    y=z.max(1); ids=np.array([],int); trace=[]
    for step in range(1,STEPS+1):
        h,p=predict(x,w)
        q=posterior(p,y,mode=='hard')
        if (step==WARM+1 and mode!='anchors_only') or (step==1 and mode=='anchors_only'):
            if mode in ['random8','anchors_only']:ids=order[:K]
            if mode=='disagree8':
                # Conditional disagreement between a prediction and its head-swapped twin.
                ids=order[np.argsort(-abs(q[order,0]-q[order,1]),kind='stable')[:K]]
            if mode=='uncertain8':
                score=np.sum(q[order]*(1-q[order]),axis=1)
                ids=order[np.argsort(-score,kind='stable')[:K]]
        if mode=='full': q=z
        if mode=='bounds':
            # Exact only for declared coefficient floors in the training world.
            neg=r+1e-12<np.array([.75,.8])
            assert not np.any(neg & (z==1))
            q[neg]=0
            q[(y[:,None]==1)&neg[:,::-1]]=1
        grad=(p-q)/len(z)
        if len(ids):
            if mode=='anchors_only':grad[:]=0
            else:grad[ids]=0
            grad[ids]=(p[ids]-z[ids])/len(ids)
        dh=(grad@w[2].T)*(1-h*h)
        for i,g in enumerate([x.T@dh,dh.sum(0),h.T@grad,grad.sum(0)]):
            v[i]=.9*v[i]+.1*g;s[i]=.999*s[i]+.001*g*g
            w[i]-=.025*(v[i]/(1-.9**step))/(np.sqrt(s[i]/(1-.999**step))+1e-8)
        if step in [1,10,60,90,150,240]:
            trace.append((step,metrics(z,predict(x,w)[1])))
    return w,ids,trace
def metrics(z,p):
    pred=(p>=.5).astype(int)
    y=z.max(1)
    # No weak label at inference. OR of the two thresholded bits.
    a=(pred.max(1)==y).mean()
    ok=(pred==z).all(1)
    mix=z.sum(1)==1
    return dict(reach_acc=a,exact_both=ok.mean(),exact_single_route=ok[mix].mean(),
        direct_acc=(pred[:,0]==z[:,0]).mean(),mediated_acc=(pred[:,1]==z[:,1]).mean(),
        false_explanation=((pred.max(1)==y)&~ok).mean(),mean_bit_brier=np.mean((p-z)**2))
def write(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    rows=[];traces=[];anchors=[]
    for rep in range(REPS):
        streams=[np.random.default_rng(k) for k in np.random.SeedSequence([2468,rep]).spawn(5)]
        X,z,r=panel(streams[0],256,40,.75,.80)
        mu=X.mean(0);sd=X.std(0);x=(X-mu)/sd
        tests={'same':panel(streams[1],512,40,.75,.80),
               'weaker':panel(streams[2],512,40,.60,.65)}
        order=streams[3].permutation(np.flatnonzero(z.max(1)))
        w0=init(streams[4])
        for mode in ['hard','soft','random8','uncertain8','disagree8','anchors_only','bounds','full','fixed_rule']:
            if mode!='fixed_rule':
                w,ids,trace=train(x,z,r,w0,mode,order)
                for step,meas in trace:traces.append(dict(rep=rep,method=mode,step=step,**meas))
                if len(ids):
                    anchors.append(dict(rep=rep,method=mode,indices=' '.join(map(str,ids)),
                         direct_only=int((z[ids]==[1,0]).all(1).sum()),mediated_only=int((z[ids]==[0,1]).all(1).sum()),
                         both=int((z[ids]==[1,1]).all(1).sum())))
            for scope,(tx,tz,tr) in tests.items():
                p=(tr+1e-12>=[.75,.8]).astype(float) if mode=='fixed_rule' else predict((tx-mu)/sd,w)[1]
                rows.append(dict(rep=rep,scope=scope,method=mode,**metrics(tz,p)))
                if mode=='soft':
                    swapped=p[:,::-1]
                    assert np.array_equal(p.max(1),swapped.max(1))
                    assert np.allclose(posterior(p,tz.max(1))[:,::-1],posterior(swapped,tz.max(1)))
                    rows.append(dict(rep=rep,scope=scope,method='soft_swap',**metrics(tz,swapped)))
    write('per_run.csv',rows);write('training.csv',traces);write('queries.csv',anchors)
    summary=[]
    for scope in tests:
        for mode in dict.fromkeys(q['method'] for q in rows):
            values=[q for q in rows if q['method']==mode and q['scope']==scope]
            row=dict(scope=scope,method=mode)
            for k in list(values[0])[3:]:
                y=np.array([q[k] for q in values])
                row[k]=y.mean();row[k+'_sd']=y.std(ddof=1)
            summary.append(row)
            print(scope,mode,*['%.2f'%(100*row[t]) for t in ('reach_acc','exact_both','exact_both_sd','direct_acc','exact_single_route','false_explanation','mean_bit_brier')])
    write('summary.csv',summary)
    print('Python',sys.version.split()[0],'NumPy',np.__version__)
if __name__=='__main__':main()
