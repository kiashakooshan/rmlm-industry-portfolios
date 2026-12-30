import pandas as pd,numpy as np,sys
from pathlib import Path
p,q=map(Path,sys.argv[1:3])
for f in ['contrasts.csv','means.csv','salts.csv','cells.csv','overlap.csv','panel.csv','receipts.csv.gz','per_graph.csv.gz']:
 if (q/f).exists():
  pd.testing.assert_frame_equal(pd.read_csv(p/f),pd.read_csv(q/f),rtol=0,atol=1e-12)
  print('PASS',f)
for f in ['predictions.npz','scores.npz']:
 if (q/f).exists():
  a,b=[np.load(d/f,allow_pickle=False) for d in (p,q)]
  assert sorted(a.files)==sorted(b.files)
  for k in a.files:np.testing.assert_array_equal(a[k],b[k])
  print('PASS',f,len(a.files))
assert (q/'means.csv').is_file()
