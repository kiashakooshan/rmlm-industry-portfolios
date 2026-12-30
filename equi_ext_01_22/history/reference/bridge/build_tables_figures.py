from pathlib import Path
import sys
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(__file__).resolve().parent
s=pd.read_csv(root/'analysis/summary.csv');d=pd.read_csv(root/'analysis/density.csv');p=pd.read_csv(root/'analysis/paired_bootstrap.csv')
labels={'HGB':'HGB (44 features)','LR':'LR (44 features)','log_pareto_partial_signed':'Log-Pareto partial, signed','log_pareto_partial_absolute':'Log-Pareto partial, absolute','log_pareto_marginal_signed':'Log-Pareto marginal, signed','log_pareto_marginal_absolute':'Log-Pareto marginal, absolute','rank_partial_signed':'Rank partial, signed','rank_partial_absolute':'Rank partial, absolute','rank_marginal_signed':'Rank marginal, signed','rank_marginal_absolute':'Rank marginal, absolute','pooled_partial':'Pooled partial','CTS':'CTS','all_pairs':'All pairs (unrestricted)'}
order=['HGB','LR','log_pareto_partial_signed','log_pareto_partial_absolute','log_pareto_marginal_signed','log_pareto_marginal_absolute','rank_partial_signed','rank_partial_absolute','rank_marginal_signed','rank_marginal_absolute','pooled_partial','CTS','all_pairs']
a=s[s.split=='development'].set_index('method');b=s[s.split=='validation'].set_index('method')
with (out/'tables/full_panel.tex').open('w') as f:
 for k in order:
  x,y=a.loc[k],b.loc[k];f.write(f'{labels[k]} & {100*x.screen_recall:.2f} & {100*x.capped_ceiling:.2f} & {100*x.precision:.2f} & {100*x.recall:.2f} & {100*x.f1:.2f} & {x.shd:.2f} & {100*y.f1:.2f} \\\\\n')
with (out/'tables/search_panel.tex').open('w') as f:
 for k in ['HGB','LR','log_pareto_partial_signed','CTS','all_pairs']:
  x,y=a.loc[k],b.loc[k];f.write(f'{labels[k]} & {x.budget:.1f} & {x.objective:.2f} & {y.objective:.2f} & {1000*x.decoder_seconds:.1f} & {1000*y.decoder_seconds:.1f} \\\\\n')
with (out/'tables/density.tex').open('w') as f:
 for k in ['HGB','LR','log_pareto_partial_signed','CTS','all_pairs']:
  z=d[(d.method==k)&(d.split=='development')].set_index('m');f.write(f'{labels[k]} & {100*z.loc[1].screen_recall:.2f} & {100*z.loc[1].f1:.2f} & {100*z.loc[4].screen_recall:.2f} & {100*z.loc[4].capped_ceiling:.2f} & {100*z.loc[4].f1:.2f} \\\\\n')
with (out/'tables/paired.tex').open('w') as f:
 for aa,bb in [('HGB','log_pareto_partial_signed'),('LR','log_pareto_partial_signed'),('HGB','LR'),('HGB','CTS'),('HGB','all_pairs'),('LR','all_pairs')]:
  rr=p[(p.a==aa)&(p.b==bb)&(p.scope=='all')&(p.metric=='f1')].set_index('split');x,y=rr.loc['development'],rr.loc['validation'];fmt=lambda r:f'{r.delta*100:+.2f} [{r.lo*100:+.2f}, {r.hi*100:+.2f}]';short={'HGB':'HGB','LR':'LR','log_pareto_partial_signed':'Signed partial','CTS':'CTS','all_pairs':'All pairs'};f.write(f'{short[aa]} -- {short[bb]} & {fmt(x)} & {fmt(y)} & {int(x.wins)}/{int(x.ties)}/{int(x.losses)} \\\\\n')
plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(6.25,2.45));names=['CTS','Signed partial','LR','HGB','All pairs'];keys=['CTS','log_pareto_partial_signed','LR','HGB','all_pairs'];xx=np.arange(5);w=.25
ax.bar(xx-w,100*a.loc[keys,'screen_recall'],w,label='Mask recall',color='.78',edgecolor='.2',linewidth=.5);ax.bar(xx,100*a.loc[keys,'capped_ceiling'],w,label='Capped ceiling',color='.52',edgecolor='.2',linewidth=.5);ax.bar(xx+w,100*a.loc[keys,'f1'],w,label='Directed F1',color='.22');ax.set_ylim(0,122);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Percent');ax.set_xticks(xx,names);ax.legend(ncols=3,loc='upper center',frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(out/'figures/screen_search.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.8,2.5));n=[128,240,1024,2048]
for lab,y,style in [('GNN',[.8901,.9227,.9045,.8724],'o-'),('MLP',[.8839,.9281,.9584,.9543],'s--'),('HGB',[.8550,.9153,.9458,.9476],'^:')]:ax.plot(n,np.array(y)*100,style,color='.2',label=lab,lw=1.4,ms=4)
ax.set_xscale('log',base=2);ax.set_xticks(n,[str(x) for x in n]);ax.set_xlabel('Observations per graph');ax.set_ylabel('Minimum-DAG F1 (%)');ax.set_ylim(82,100);ax.grid(alpha=.2);ax.legend(frameon=False,ncols=3,loc='lower right');fig.tight_layout();fig.savefig(out/'figures/sample_size.pdf');plt.close(fig)
