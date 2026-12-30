"""Exploratory paired input intervention on the consumed positive-max diagnostic."""
import io,sys,tempfile,hashlib,zipfile,json,os
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
from sklearn.metrics import average_precision_score
from graphlib import TopologicalSorter
out=Path(__file__).resolve().parent
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()=='87969516416621c4193eca7f71cd1245b3fba5a66a0fea88ecaac4f592e8d7f5'
z=zipfile.ZipFile(sys.argv[1])
temp=tempfile.TemporaryDirectory()
for name in z.namelist():
    if name.startswith('frozen_primary/'):z.extract(name,temp.name)
root=Path(temp.name)/'frozen_primary/experiments/equi_ext_gnn'
sys.path.insert(0,str(root))
from gnn import EdgeNet,features,mask_top,direct,evidence,adjusted
cfg=json.loads((root/'extension/selection.json').read_text())
sc=joblib.load(root/'scaler.joblib')
nets={}
for model in cfg['epochs']:
    net=EdgeNet(model.startswith('gnn'))
    net.load_state_dict(torch.load(root/'extension'/(model+'.pt'),weights_only=True))
    nets[model]=net.eval()
def load(n):return np.load(io.BytesIO(z.read(n)),allow_pickle=False)
ss=load('predictions/scores_masks.npz')
ps=load('predictions/predictions.npz')
data=pd.read_csv(z.open('panel/ledger.csv')).query("mode=='original' and family=='positive_max'")
rows=[]
for base,q in data.groupby('base'):
    ident=q.set_index('n').loc[2048,'id']
    x=np.loadtxt(z.open(f'panel/inputs/{ident}.csv'),delimiter=',')
    f=features(x)[1].astype(np.float32)
    anchor=features(x[:240])[1].astype(np.float32)
    assert np.isclose(anchor[0,0,23],np.log(240)) and np.isclose(f[0,0,23],np.log(2048))
    y=load('panel/targets/'+base+'.npz')['minimal'].astype(bool)
    off=~np.eye(len(y),dtype=bool)
    for cond,cols in [('observed',[]),('n_only',[23]),('k_only',[25]),('both',[23,25])]:
        v=f.copy()
        for col in cols:v[:,:,col]=anchor[:,:,col]
        t=torch.tensor(sc.transform(v.reshape(-1,44)).reshape(v.shape),dtype=torch.float32)
        for name,net in nets.items():
            with torch.no_grad():s=net(t).sigmoid().numpy().astype(float)
            np.fill_diagonal(s,0)
            mask=mask_top(s,5*len(s));th=cfg['thresholds'][name]
            a=direct(np.where(mask,s,0),th)
            mx,ad=evidence(x,a,mask);b=direct(adjusted(s,mask,mx,ad,'max',5.),th)
            key=ident+'__'+name+'__'
            if cond=='observed':
                for ar,ref in [(s,ss[key+'score']),(mask,ss[key+'mask']),(a,ps[key+'direct']),(b,ps[key+'conditional'])]:
                    assert np.array_equal(ar,ref),(name,key,np.max(np.abs(ar.astype(float)-ref.astype(float))))
            for dec,g in [('conditional',b),('direct',a)]:
                list(TopologicalSorter({k:set(np.flatnonzero(g[:,k])) for k in range(len(g))}).static_order())
                tp=int((g&y).sum());fp=int(g.sum()-tp);fn=int(y.sum()-tp)
                rows.append(dict(base=base,d=len(y),model=name,arch=name[:3],seed=int(name[-2:]),condition=cond,decoder=dec,k_anchor=round(np.exp(anchor[0,0,25])),k_large=round(np.exp(f[0,0,25])),tp=tp,fp=fp,fn=fn,edges=int(g.sum()),f1=2*tp/(2*tp+fp+fn),precision=tp/max(1,g.sum()),recall=tp/y.sum(),ap=average_precision_score(y[off],s[off]),screen=(mask&y).sum()/y.sum()))
    print(base,flush=True)
df=pd.DataFrame(rows)
assert len(df)==640
df.to_csv(out/'feature_probe.csv',index=False)
cols=['f1','ap','screen','tp','fp','edges','precision','recall']
p=df.query('seed>=44').groupby(['arch','decoder','condition'])[cols].mean()
p.to_csv(out/'probe_primary_seeds.csv')
print(p.to_string())
print(df.query("decoder=='conditional'").pivot_table(index='model',columns='condition',values='f1'))
x=df.query("decoder=='conditional' and arch=='gnn' and seed>=44").pivot_table(index='base',columns='condition',values='f1')
x['both_minus_observed']=x.both-x.observed
x.to_csv(out/'probe_by_root.csv')
