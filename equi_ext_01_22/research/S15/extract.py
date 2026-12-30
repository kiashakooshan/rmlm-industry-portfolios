from pathlib import Path
import zipfile,io,hashlib,sys
def sub(z,k):return zipfile.ZipFile(io.BytesIO(z.read(next(a for a in z.namelist() if k in a and a.endswith('.zip')))))
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='3c789915ed899a986dd6153853429475aa3f962f735c99408376f22f15455513'
w=sub(sub(sub(zipfile.ZipFile(src),'Closeout'),'Experimental'),'original_handoff')
out=Path('src');out.mkdir(exist_ok=True)
m=w.read('source/models.joblib')
assert hashlib.sha256(m).hexdigest()=='a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7'
(out/'models.joblib').write_bytes(m)
code='import numpy as np, networkx as nx, hashlib\nfrom scipy.stats import rankdata\n'
for name,a,b in [('pilot','def features','def matrix'),('run_decoder_audit','def exact_mask','def fixed'),('decoder','def prep','def metric')]:
 s=w.read('source/'+name+'.py').decode();code+=s[s.index(a):s.index(b)]+'\n'
(out/'original.py').write_text(code)
a=sub(w,'Feature_Ablation')
for key in ['data/fit_inputs.csv','fit.log']:
 (out/Path(key).name).write_bytes(a.read(key))
(out/'source_report.txt').write_text('\n'.join(line for line in w.read('source/REPORT.md').decode().splitlines() if '458,280' in line or 'prior .71' in line))
