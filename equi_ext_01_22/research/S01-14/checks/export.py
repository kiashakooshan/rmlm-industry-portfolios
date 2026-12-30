"""Optional extraction from the existing public replay. Never load a model."""
import zipfile,io,csv,hashlib,sys,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent
def sub(z,f):return zipfile.ZipFile(io.BytesIO(z.read(f)))
z=zipfile.ZipFile(sys.argv[1])
a=sub(z,'inputs/EQUI_EXT_Final_Closeout_Handoff.zip')
r=sub(a,'evidence/EQUI_EXT_Final_Experimental_Reproducibility(1).zip')
w=sub(r,'final_repro/original_handoff.zip')
p=sub(w,'public_clean_panel.zip')
def rows(z,f):return list(csv.DictReader(io.StringIO(z.read(f).decode())))
D={(i['id'],i['method']):i for s in ['dev','val'] for i in rows(r,'final_repro/results_'+s+'/per_graph.csv')}
def save(filename,arr):
 with open(out/filename,'w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=arr[0]);wr.writeheader();wr.writerows(arr)
records=[]
with zipfile.ZipFile(out/'public.zip','w',zipfile.ZIP_DEFLATED) as data:
 for entry in rows(p,'ledger.csv'):
  idx=entry['id'];split=entry['partition']
  assert split in ['development','validation']
  dr='final_repro/results_'+('dev' if split=='development' else 'val')+'/'
  q=D[idx,'HGB']
  f=r.read(dr+idx+'.npz');assert hashlib.sha256(f).hexdigest() in r.read(dr+'PREDICTIONS.sha256').decode()
  f=np.load(io.BytesIO(f),allow_pickle=False)
  def array(k):
   raw=p.read(split+'/'+idx+'/'+k+'.csv');assert hashlib.sha256(raw).hexdigest()==entry[k+'_sha256']
   return np.loadtxt(io.BytesIO(raw),delimiter=',')
  buf=io.BytesIO()
  np.savez(buf,X=array('X'),target=array('minimal').astype(bool),mask=f['HGB__mask'],dag=f['HGB__dag'],all_dag=f['all_pairs__dag'])
  data.writestr(idx+'.npz',buf.getvalue())
  records.append({k:q[k] for k in ['id','split','scenario','d','n','m','objective','tie','f1']})
assert len(records)==108
save('public.csv',records)
print('source_sha256',hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
print('decoder_sha256',hashlib.sha256(w.read('source/decoder.py')).hexdigest())
