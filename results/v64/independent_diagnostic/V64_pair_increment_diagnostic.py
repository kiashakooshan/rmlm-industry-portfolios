import sys, pathlib, numpy as np, pandas as pd, json, zipfile, io, argparse
parser=argparse.ArgumentParser(); parser.add_argument('--fixtures',type=pathlib.Path,required=True); parser.add_argument('--handoff',type=pathlib.Path,required=True); parser.add_argument('--output',type=pathlib.Path,required=True); args=parser.parse_args()
sys.path.insert(0,str(args.fixtures/'code'))
import v63_reference as r
from sklearn.metrics import average_precision_score

def increment_coeff(Q,groups,weights):
    # Q rows are angular coordinates squared (or oracle squared atoms).
    d=Q.shape[1]; B=np.zeros((d,d)); prev=[]
    for t,G in enumerate(groups):
        base=np.max(Q[:,prev],axis=1) if prev else np.zeros(len(Q))
        for i in G:
            B[i,i]=np.dot(weights,np.maximum(Q[:,i]-base,0))
        S=prev+list(G)
        for j in G:
            other=[v for v in S if v!=j]
            M=np.max(Q[:,other],axis=1) if other else np.zeros(len(Q))
            for i in [v for g in groups[t+1:] for v in g]:
                B[i,j]=np.dot(weights,np.minimum(np.maximum(Q[:,i]-M,0),np.maximum(Q[:,j]-M,0)))
        prev=S
    return B

for p in sorted((args.fixtures/'inputs').glob('hand_*_oracle.npz')):
    z=np.load(p);A=z['A'];groups=json.loads(str(z['groups_json'])); B=increment_coeff(A.T**2,groups,np.ones(len(A)));print(p.stem,np.max(np.abs(B-A*A)))
rows=[]
with zipfile.ZipFile(args.handoff) as z:
 for gid in range(10000,10020):
    with np.load(io.BytesIO(z.read(f'handoff/inputs/devgraph_{gid}.npz'))) as f:
      X=f['X']; truth=set(map(tuple,f['truth_edges'])); k=int(f['k2']); delta=float(f['delta']);
    p=args.fixtures/f'expected_R/pool_{gid}/generations.csv'; gs=pd.read_csv(p); groups=[g.node.dropna().astype(int).tolist() for _,g in gs.groupby('generation',sort=True)];
    # check inputs agree with the archived R input
    Xref=pd.read_csv(args.fixtures/f'inputs/pool_{gid}.csv').to_numpy(); assert np.allclose(X,Xref,rtol=1e-14,atol=1e-14)
    F=r.frechet_reference(X); _,ids,Q,_=r._tail(F,k,sort_squares=True);B=increment_coeff(Q,groups,np.full(len(Q),X.shape[1]/len(Q))); norms=np.sqrt(B.sum(1)); A=np.sqrt(B)/np.where(norms>0,norms,1)[:,None];
    # Diagnostic only: use unchanged reference threshold for comparison, record undefined tiny denominators; no abstention certification.
    diag=np.diag(A); res=r.margins_reference(A,delta); E=res['edges']; tp=len(E&truth); fp=len(E-truth); fn=len(truth-E)
    bad=diag<=1e-6; uncertain=bad[:,None]|bad[None,:]
    for m in np.flatnonzero(bad):
        uncertain |= (A[:,m,None]*A[m,None,:])>0
    uncertain |= np.isfinite(res['margins']) & (np.abs(res['margins']-delta)<=1e-10*np.maximum(1,np.maximum(np.abs(A),np.abs(res['H']))))
    np.fill_diagonal(uncertain,False)
    E_safe={(j,i) for j,i in E if not uncertain[i,j]}; ts=len(E_safe&truth); fs=len(E_safe-truth); ns=len(truth-E_safe)
    rows.append(dict(gid=gid,F1=2*tp/(2*tp+fp+fn),F1_diagnostic_safe=2*ts/(2*ts+fs+ns),coverage=1-uncertain.sum()/(len(A)*(len(A)-1)),n_zero_diagonals=int(np.sum(diag==0)),n_zero_rows=int(np.sum(norms==0)),n_pred=len(E),n_truth=len(truth),TP=tp,FP=fp,FN=fn))
df=pd.DataFrame(rows); print(df.to_string(index=False));print(df.mean(numeric_only=True)); df.to_csv(args.output,index=False)
