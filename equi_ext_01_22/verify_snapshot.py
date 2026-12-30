"""Read only. No imports from archived experiments."""
import csv,hashlib,collections
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,why):
    if not ok: raise ValueError(why)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
with (root/'FILES.tsv').open(encoding='utf-8') as f:
    files=list(csv.DictReader(f,delimiter='\t'))
for f in files:
    p=(root/f['path']).resolve()
    check(root in p.parents and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'],f['path'])
pilot=root/'research/S19/results/pilot'
g=read(pilot/'graphs.csv')
D={(x['id'],x['method']):x for x in g}
ids=sorted(set(x['id'] for x in g))
check(len(D)==len(g)==512 and len(ids)==128,'pilot size')
s=lambda v: int(v>0)-int(v<0)
t=collections.Counter()
h=f=0
for i in ids:
    a,b=D[i,'full'],D[i,'control']
    x=float(a['mask_recall'])-float(b['mask_recall'])
    y=float(a['f1'])-float(b['f1'])
    h+=x
    f+=y
    t[s(x),s(y)]+=1
check([t[1,j] for j in [1,0,-1]]==[14,47,7],'subset')
check(abs(h*100/128-.6831612597913126)<1e-8 and abs(f*100/128-.029550298863816438)<1e-8,'effects')
n=read(pilot/'nodes.csv')
check([sum(int(z['missing'])>0 for z in n),sum(int(z['parent_flag']) for z in n if int(z['missing'])),sum(int(z['parent_flag']) for z in n if not int(z['missing']))]==[2390,690,2],'alarms')
print('PASS',len(files),'hashed files, 128 graphs, 14/47/7, flags 690/2390 plus 2 false.')
