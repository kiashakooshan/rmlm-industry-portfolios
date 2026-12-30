import numpy as np,pandas as pd,sys
from pathlib import Path
if not __debug__:raise RuntimeError('asserts required')
a,b=map(Path,sys.argv[1:3])
s,t=[np.load(p/'scores.npz',allow_pickle=False) for p in (a,b)]
assert set(s)==set(t) and len(s)==270
for k in s:np.testing.assert_array_equal(s[k],t[k])
count=0
for f in a.glob('*.csv'):
 if not (b/'fits.json').exists() and f.name in ['splits.csv','fit_inputs.csv']:continue
 pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(b/f.name),atol=1e-12,rtol=0)
 count+=1
if (b/'fits.json').exists():assert (a/'fits.json').read_bytes()==(b/'fits.json').read_bytes()
print('PASS',count,'CSV tables and',len(s),'scores')
