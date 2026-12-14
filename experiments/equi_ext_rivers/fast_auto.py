from run_rivers import *
from qtreeAutoSelect import generateSubsamples,qtreeAutoSelect
from utils import _appendModelInfo
import QTree as qt
import pickle

def fastspan(W,isMin=True):
    s=np.array(W,dtype=float);mask=~np.eye(len(s),dtype=bool)
    if not np.isfinite(s[mask]).all():raise ValueError('nonfinite off-diagonal QTree weights')
    if np.any(s[mask]==0):
        # Official networkx construction omits zero-weight edges; do not silently reinterpret.
        if isMin:raise ValueError('zero dispersion off diagonal')
        # For centroid, zeros may be absent. Use a penalty to prohibit them, verify output.
        s[mask&(s==0)]=-1e6
    a=tree(-s if isMin else s)
    if not isMin and (np.asarray(W)[a]==0).any():raise ValueError('centroid needs a zero edge absent from official graph')
    G=nx.DiGraph();G.add_nodes_from(range(len(s)));G.add_weighted_edges_from((int(i),int(j),float(W[i,j])*(-1 if not isMin else 1)) for i,j in zip(*np.where(a)));return G

def fastfit(df):
    d=len(df.columns);w=df.shape[0]-df.isna().sum();s=np.stack([quantileDispersion(i,df,.05,.8,w) for i in range(d)])
    return fastspan(s),s

records=[];fails=[];checks=[]
for f in sorted((qroot/'qtree/data').glob('*/data.pk')):
    river=f.parent.name;df,labels,y=pd.read_pickle(f);y=np.asarray(y,bool);cc=df.dropna()
    for mode,dd in [('complete',cc),('original',df)]:
        if mode=='original' and len(cc)==len(df):continue
        try:
            official=QTree(smallR=.05,q=.8,weights='nan').fit(dd).astype(bool)
            G,s=fastfit(dd);a=nx.to_numpy_array(G).astype(bool);gap=abs(s[a].sum()-s[official].sum());same=np.array_equal(a,official)
            checks.append(dict(river=river,mode=mode,objective_gap=gap,identical=same)); assert gap<1e-9
        except Exception as e:fails.append(dict(river=river,mode=mode,stage='validation',error=repr(e)))
pd.DataFrame(checks).to_csv(ROOT/'fast_solver_checks.csv',index=False)
print('fixed validations',checks,flush=True)
qt.spanTree=fastspan
for f in sorted((qroot/'qtree/data').glob('*/data.pk')):
    river=f.parent.name;df,labels,y=pd.read_pickle(f);y=np.asarray(y,bool);cc=df.dropna()
    for mode,dd in [('complete',cc),('original',df)]:
        if mode=='original' and len(cc)==len(df):continue
        try:
            folder=ROOT/'scratch_fast'/river/mode;folder.mkdir(parents=True,exist_ok=True)
            samples=generateSubsamples(dd,str(folder),nrep=10,frac=.75)
            cv,idx=qtreeAutoSelect(samples,str(folder),q_range=[.7,.725,.75,.775,.8,.825,.85,.875,.9],smallR_range=[.05],weights='nan',refit=True,saveAll=True)
            cv.drop(columns=['e_T']).assign(river=river,mode=mode,selected=lambda a:a.index==idx).to_csv(ROOT/f'auto_{river}_{mode}.csv',index=False)
            r=cv.loc[idx];q=float(r.q)
            with open(folder/_appendModelInfo('trees_on_subsamples',q,.05),'rb') as fi:ts,rs,et,var=pickle.load(fi)
            records.append(record(river,mode,'QTree_auto10_accelerated',y,np.mean(ts,axis=0),np.asarray(r.e_T,bool),q,float(r.var_T)))
        except Exception as e:fails.append(dict(river=river,mode=mode,stage='auto',error=repr(e)));traceback.print_exc()
        pd.DataFrame(records).to_csv(ROOT/'auto_results.csv',index=False);pd.DataFrame(fails,columns=['river','mode','stage','error']).to_csv(ROOT/'auto_failures.csv',index=False)
        print(river,mode,records[-1] if records else None,flush=True)
