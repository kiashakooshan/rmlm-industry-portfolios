from pathlib import Path
import numpy as np, pandas as pd, sys,json
f,a=map(Path,sys.argv[1:])
for p in Path('bridge/frozen').glob('*.npz'):
 x,y=np.load(p),np.load(f/p.name)
 assert set(x.files)==set(y.files)
 for k in x.files:np.testing.assert_array_equal(x[k],y[k])
 def load(q):return {k:v for k,v in json.loads(q.with_suffix('.json').read_text()).items() if not k.endswith('_s')}
 assert load(p)==load(f/p.name)
for p in Path('bridge/analysis').glob('*.csv'):
 def read(z):return pd.read_csv(z).drop(columns=['reference_s','exact_s'],errors='ignore')
 pd.testing.assert_frame_equal(read(p),read(a/p.name),rtol=1e-12,atol=1e-12)
print('All scientific outputs match the archived results.')
