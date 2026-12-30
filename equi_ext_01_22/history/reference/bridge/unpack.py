from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
def unpack(f,d,manifest,n,digest=None):
 d=Path(d);d.mkdir()
 with ZipFile(f) as z:
  assert z.testzip() is None
  for name in z.namelist():
   assert (d/name).resolve().is_relative_to(d.resolve())
  z.extractall(d.parent if d.name=="final_repro" else d)
 m=d/manifest
 if digest:assert sha256(m.read_bytes()).hexdigest()==digest
 lines=m.read_text().strip().splitlines()
 assert len(lines)==n
 for l in lines:
  h,key=l.split(maxsplit=1)
  assert sha256((d/key).read_bytes()).hexdigest()==h,key
 print(d,len(lines),'verified')
unpack('inputs/EQUI_EXT_Final_Closeout_Handoff.zip','close','SHA256SUMS',95,'ec9227c792754c04664558f37eea55119f08b31c3907b4e991d52f858236e508')
unpack('close/evidence/EQUI_EXT_Final_Experimental_Reproducibility(1).zip','final_repro','SHA256SUMS',142)
unpack('final_repro/original_handoff.zip','legacy','SHA256SUMS',40)
unpack('close/reference/R_REFERENCE_FIXTURES.zip','fixtures','SHA256SUMS.txt',2709)
