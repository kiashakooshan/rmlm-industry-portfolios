from pathlib import Path
import sys,pandas as pd,numpy as np
src,dst=map(Path,sys.argv[1:3])
if not __debug__:raise RuntimeError('assertions required')
for name in ['effects.csv','effects_per_graph.csv.gz','metrics.csv.gz','means.csv','receipts.csv']:
 if name.startswith('effects') or (dst/'metrics.csv.gz').exists():
  pd.testing.assert_frame_equal(pd.read_csv(src/name),pd.read_csv(dst/name),atol=1e-12,rtol=0)
  print('PASS',name)
t=pd.read_csv(dst/'effects_per_graph.csv.gz')
cols=t.columns[8:]
a=t[t['mode']=='net'].set_index('id')[cols].sort_index()
for level in ['group','feature']:
 b=t[(t.level==level)&(t['mode']=='allocated')].groupby('id')[list(cols)].sum()
 np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
print('PASS graph-level efficiency across all metrics and panels')
