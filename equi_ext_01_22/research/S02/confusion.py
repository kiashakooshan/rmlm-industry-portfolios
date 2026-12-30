"""Replay main soft arm to measure predictions conditional on each true state."""
from study import *
def run():
    records=[]
    for rep in range(REPS):
        streams=[np.random.default_rng(k) for k in np.random.SeedSequence([2468,rep]).spawn(5)]
        X,z,r=panel(streams[0],256,40,.75,.80)
        mu=X.mean(0);sd=X.std(0);x=(X-mu)/sd
        tx,tz,_=panel(streams[1],512,40,.75,.80)
        order=streams[3].permutation(np.flatnonzero(z.max(1)))
        w,_,_=train(x,z,r,init(streams[4]),'soft',order)
        p=predict((tx-mu)/sd,w)[1]
        with (ROOT/'per_run.csv').open() as f:
            base=next(t for t in csv.DictReader(f) if t['scope']=='same' and t['method']=='soft' and int(t['rep'])==rep)
        assert float(base['exact_both'])==metrics(tz,p)['exact_both']
        table=np.zeros((4,4),int)
        np.add.at(table,(tz@[2,1],(p>=.5)@[2,1]),1)
        for i,row in enumerate(table):
            records.append(dict(rep=rep,truth=format(i,'02b'),**{'pred_'+format(j,'02b'):v for j,v in enumerate(row)}))
    write('confusion.csv',records)
    tab=np.array([list(t.values())[2:] for t in records]).reshape(REPS,4,4).sum(0)
    print(tab);print(100*tab/tab.sum(1)[:,None])
if __name__=='__main__':run()
