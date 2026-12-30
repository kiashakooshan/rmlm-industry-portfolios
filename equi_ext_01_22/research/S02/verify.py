"""Independent checks on output rows and replay of code in a temporary directory."""
import tempfile,shutil,subprocess,sys,csv,hashlib,math
from pathlib import Path
root=Path(__file__).resolve().parent
def load(n):
    with open(root/(n+'.csv')) as f:return list(csv.DictReader(f))
def check():
    for n,k in [('per_run',480),('followup',960),('sensitivity',1920)]:
        rr=load(n);assert len(rr)==k
        for r in rr:
            assert abs(float(r['reach_acc'])-float(r['exact_both'])-float(r['false_explanation']))<1e-12
            assert all(0<=float(r[c])<=1 for c in ['mean_bit_brier','exact_both','exact_single_route','direct_acc','reach_acc'])
            assert all(512*float(r[c])==int(512*float(r[c])) for c in ['exact_both','direct_acc','reach_acc'])
    assert len(load("training"))==24*8*6
    for n in ['queries','followup_queries']:
        for row in load(n):assert sum(int(row[c]) for c in ['both','direct_only','mediated_only'])==8
    with tempfile.TemporaryDirectory() as d:
        for name in ['study.py','followup.py','sensitivity.py','confusion.py']:
            shutil.copy(root/name,d)
            subprocess.run([sys.executable,name],cwd=d,check=True,stdout=subprocess.DEVNULL)
        for csvfile in sorted(root.glob('*.csv')):
            new=Path(d)/csvfile.name
            assert csvfile.read_bytes()==new.read_bytes(),csvfile.name
            print(csvfile.name,hashlib.sha256(new.read_bytes()).hexdigest())
    print("Passed. Byte-for-byte reproduction on this machine.")
if __name__=='__main__':check()
