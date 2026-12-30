"""Exploratory sensitivity on third stream, disclosed design information.
Simulates same units, independent log noise. No selection among nine configurations.
"""
from followup import *
def main3():
    out=[]
    for rep in range(REPS):
        ss=np.random.SeedSequence([4680,rep]).spawn(6)
        rng=[np.random.default_rng(a) for a in ss]
        X,z,_=panel(rng[0],256,40,.75,.8);mu=X.mean(0);sd=X.std(0)
        base=rng[3].permutation(np.flatnonzero(z.max(1)));w0=init(rng[4])
        models={m:train((X-mu)/sd,z,None,w0,m,base)[0] for m in ['random8','full']}
        for j,(scope,dc,mc) in enumerate([('same',.75,.8),('weaker',.60,.65)],1):
            tz,A,B,C=with_raw(rng[j],512,40,dc,mc)
            for noise in [0.,.01]:
                a,b,c=[t*np.exp(noise*rng[5].normal(size=t.shape)) for t in (A,B,C)]
                dest=scope+('_jitter' if noise else '')
                ac=(c/a).min(1);bc=(c/b).min(1);ab=(b/a).min(1)
                x=np.column_stack([np.log(ac),np.log(bc),corr(a,c),corr(b,c),corr(a,b)])
                def logrow(method,tau,margin,p):
                    out.append(dict(rep=rep,scope=dest,method=method,tau=tau,margin=margin,**metrics(tz,p)))
                for m,w in models.items():
                    logrow(m,'','',predict((x-mu)/sd,w)[1])
                # Uses extra structural knowledge that the AB coefficient is .80.
                # 'observed_AB' is also reported; it uses the empirical AB ratio instead.
                for label,factor in [('known_AB',.80),('observed_AB',ab)]:
                    for tau in [.30,.40,.50]:
                        for margin in [.025,.05,.10]:
                            med=bc>=tau
                            direct=(ac>=tau)&(~med|(ac>np.exp(margin)*factor*bc))
                            logrow(label,tau,margin,np.column_stack([direct,med]).astype(float))
    write('sensitivity.csv',out)
    for scope in ['same','same_jitter','weaker','weaker_jitter']:
        for label in ['known_AB','observed_AB','random8','full']:
            g=[q for q in out if q['scope']==scope and q['method']==label]
            a=[np.mean([q['exact_both'] for q in g if (q['tau'],q['margin'])==k]) for k in set((q['tau'],q['margin']) for q in g)]
            print(scope,label,'range',round(100*min(a),2),round(100*max(a),2))
if __name__=='__main__':main3()
