"""Validate the published tables from saved data, without invoking any estimator.
Run from the directory containing unpacked fixtures, legacy, final_repro, bridge."""
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile
import io, re, pandas as pd,numpy as np, json, hashlib
assert __debug__
b=Path('bridge'); t=(b/'proposal.tex').read_text()
a=Path('final_repro/analysis');e=Path('legacy/evidence')
assert t.count('\\begin{table}')==18
for rowfile in (b/'tables').glob('*.tex'):
 assert all(row in t for row in rowfile.read_text().strip().splitlines())
s=pd.read_csv(b/'replay/reference/REFERENCE_EXECUTION_STATUS.csv')
x=pd.read_csv(b/'replay/reference/REFERENCE_STAGE_CHECKS.csv')
assert len(s)==49 and (s.R_status==s.Python_status).all() and sum(s.R_status=='OK')==43
assert len(x)==869 and x.passed.all()
assert pd.read_csv('fixtures/inputs/cases.csv').input_path.nunique()==35
for i,c in [(1,31),(2,11499),(3,14)]:
 v=json.loads((b/f'replay/step_{i}.log').read_text());assert v['checks']==v['passed']==c
print('Offline checks PASS')
def values(what):
 data=t.split('label{tab:'+what+'}')[1].split('\\end{tabular}')[0].split('\\midrule',1)[1]
 out=[]
 for r in data.split('\\\\'):
  if '&' not in r:continue
  out.append([float(h.replace(',','').replace('\\%','')) for h in r.split('&')[1:]])
 return np.array(out)
cols=['directed_f1','minimal_f1','precision','recall','shd']
hist=pd.read_csv(b/'blind_scored.csv')
h=hist.groupby('method').mean(numeric_only=True).loc[['conditional_max','direct_masked','direct_full','learned_decoder','cts_decoder'],cols]
g=pd.read_csv(e/'challenge_summary.csv').sort_values('gamma')[cols]
assert np.allclose(pd.concat([h,g]).values*[100,100,100,100,1],values('blind'),atol=.005,rtol=0)
d=hist.pivot(index='id',columns='method',values='directed_f1');v=d.learned_decoder-d.cts_decoder
assert (sum(v>0),sum(v==0),sum(v<0))==(73,31,4) and round(v.mean()*100,3)==6.714
print('Table 4, historical blind contrast PASS')
with ZipFile(e/'EQUI_EXT_V7.2_Analysis.zip') as z:
 y=pd.read_csv(io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith('data/effects.csv')))))
 y=y[(y.m==4)&(y.level=='group')&(y['mode']=='allocated')&(y.metric=='recall')]
 z=y.pivot(index='term',columns='partition',values='estimate').loc[['partial','gain','counts']].values*100
 assert np.allclose(np.vstack([z,z.sum(0)]),values('owen'),atol=.005,rtol=0)
print('Table 5, feature credit PASS')
def report(name,keys,idx):
 lines=(e/(name+'_REPORT.md')).read_text().splitlines()
 rr=[[x.strip() for x in row.split('|')[1:-1]] for row in lines if row.startswith('|')]
 return [float(next(r for r in rr if r[0]==key)[idx]) for key in keys]
keys=['GNN','MLP','HGB']
arr=[report('neural_ood',keys,4),report('training_robustness',keys,5),report('training_robustness',keys,4)]
assert np.allclose(np.array(arr)*100,values('neural'))
keys=['Spearman correlation','CTS','Empirical joint tail','HGB raw','MLP raw','GNN raw']
assert np.allclose(np.array([report('finance',keys,i) for i in [1,2]]).T,values('finance'))
print('Tables 6-7, internal numerical reports PASS')
code=(b/'build_tables_figures.py').read_text().split('plt.rcParams')[0]
code=code.replace(',matplotlib','').replace("matplotlib.use('Agg')",'').replace('import matplotlib.pyplot as plt','').replace('root=Path(sys.argv[1]); out=Path(__file__).resolve().parent','root=Path("final_repro");out=tmp')
from tempfile import TemporaryDirectory
with TemporaryDirectory() as temp:
 tmp=Path(temp);(tmp/'tables').mkdir()
 exec(code,{'tmp':tmp})
 for f in (tmp/'tables').glob('*.tex'):
  assert f.read_text().strip()==(b/'tables'/f.name).read_text().strip(),f
ov=pd.read_csv(a/'overlap_summary.csv')
for r in ov.itertuples():
 for k in ['intersection','union','HGB_exclusive','HGB_exclusive_used','LR_exclusive_used']:
  assert format(getattr(r,k),',') in t
 for k in ['macro_intersection_fraction','pooled_intersection_fraction','macro_jaccard','pooled_jaccard']:
  assert format(100*getattr(r,k),'.2f') in t
 assert f'{r.identical_dag}/54' in t
tt=pd.read_csv(a/'tie_diagnostic.csv');print(tt.groupby('mode').mask_equal.sum())
assert sorted(tt.groupby('mode').mask_equal.sum())==[7,9,18]
chk=pd.read_csv(a/'checks.csv')
assert len(chk)==1404 and chk.acyclic.all() and chk['empty'].sum()==13 and chk[chk['empty']].id.nunique()==1
for split,hs,us in [('development',74.582,74.788),('validation',76.282,76.740)]:
 m=pd.read_csv(a/'summary.csv');m=m[m.split==split].set_index('method')
 assert round(100*m.loc['HGB','f1'],3)==hs and round(100*m.loc['all_pairs','f1'],3)==us
 assert round((1-m.loc['HGB','budget']/m.loc['all_pairs','budget'])*100,2)==86.65
print('Tables 8-12, pooled space, saved checks and four sets of generated rows PASS')
m=pd.read_csv(b/'analysis/macro.csv').set_index('method').loc[['Eq32','direct','conditional','exact']]
arr=m[['precision','recall','f1','shd','edges']].values*[100,100,100,1,1]
assert np.allclose(arr,values('pilot'),rtol=0,atol=.005)
rr=pd.read_csv(b/'analysis/runs.csv')
gr=pd.read_csv(b/'analysis/graphs.csv').set_index(['id','method'])
for row,line in zip(rr.itertuples(),(b/'tables/individual.tex').read_text().splitlines(),strict=True):
 u=[row.d,row.topology.replace('_','-'),row.rep,row.truth,row.r,row.delta,gr.loc[(row.id,'Eq32'),'edges']]
 u.extend(f"{100*gr.loc[(row.id,k),'f1']:.2f}" for k in m.index[[0,3,1,2]])
 assert line.split('\\')[0].strip()==' & '.join(map(str,u))
assert rr.fail.sum()==0 and rr.ties.eq(1).all() and rr.truth.mean()==69.125
assert sum(1 for k in rr.id for v in json.loads((b/'frozen'/(k+'.json')).read_text())['grid'] if not v['error'])==800
print('Tables 13 and 18, per-case and macro values PASS')
for sd in [8,10]:
 for margin in [0,2]:
  assert f'{100*NormalDist().cdf((3.10-margin)*12/sd-1.96):.2f}' in t
print('Table 15 planning calculation PASS')
print('Tables 1-3, 14, 16-17 are narrative, feature inventory, evidence map or design. See README for manual checks.')
