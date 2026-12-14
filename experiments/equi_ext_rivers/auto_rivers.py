from run_rivers import *
from qtreeAutoSelect import generateSubsamples,qtreeAutoSelect
from utils import _appendModelInfo
import pickle
records=[];fails=[]
for f in sorted((qroot/'qtree/data').glob('*/data.pk')):
    river=f.parent.name;df,labels,y=pd.read_pickle(f);y=np.asarray(y,bool);cc=df.dropna()
    for mode,dd in [('complete',cc),('original',df)]:
        if mode=='original' and len(cc)==len(df):continue
        try:
            folder=ROOT/'scratch'/river/mode;folder.mkdir(parents=True,exist_ok=True)
            samples=generateSubsamples(dd,str(folder),nrep=10,frac=.75)
            cv,idx=qtreeAutoSelect(samples,str(folder),q_range=[.7,.725,.75,.775,.8,.825,.85,.875,.9],smallR_range=[.05],weights='nan',refit=True,saveAll=True)
            cv.drop(columns=['e_T']).assign(river=river,mode=mode,selected=lambda a:a.index==idx).to_csv(ROOT/f'auto_{river}_{mode}.csv',index=False)
            r=cv.loc[idx];q=float(r.q)
            with open(folder/_appendModelInfo('trees_on_subsamples',q,.05),'rb') as fi:ts,rs,et,var=pickle.load(fi)
            records.append(record(river,mode,'QTree_official_auto10',y,np.mean(ts,axis=0),np.asarray(r.e_T,bool),q,float(r.var_T)))
        except Exception as e:fails.append(dict(river=river,mode=mode,error=repr(e)));traceback.print_exc()
        pd.DataFrame(records).to_csv(ROOT/'auto_results.csv',index=False);pd.DataFrame(fails,columns=['river','mode','error']).to_csv(ROOT/'auto_failures.csv',index=False)
        print(river,mode,records[-1] if records else None,flush=True)
