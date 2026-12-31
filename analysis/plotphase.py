from pathlib import Path
import shutil, json,sys,statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path('figures');out.mkdir(exist_ok=True)

data=Path(sys.argv[1]) if len(sys.argv)>1 else Path('data')
fig,ax=plt.subplots(3,1,figsize=(8.55,4.5),sharex=True,gridspec_kw={'height_ratios':[1,1.2,.55]},layout='constrained')
read=lambda f:[json.loads(x) for x in f.read_bytes().splitlines()]
N=3 if all((data/g/'val.jsonl').exists() for g in ['nav-pi0.5-05','nav-pi0.5-06']) else 2
for j,names in enumerate([['NAV-01','nav-pi0.5-03','nav-pi0.5-05'],['nav-pi0.5-2','nav-pi0.5-04','nav-pi0.5-06']]):
 for stage,g in enumerate(names[:N]):
  tr,va=[read(data/g/(x+'.jsonl')) for x in ('train','val')]
  assert len(tr)==860 and len(va)==22
  col=['#135f80','#bf5720'][j];x=np.array([r['step'] for r in tr])
  loss=np.array([r['loss'] for r in tr])
  ax[0].plot(x[24:],np.convolve(loss,np.ones(25)/25,'valid'),color=col,lw=1.6,label=['Pi0.5_originPh','Pi0.5_augPh'][j] if not stage else None)
  ax[1].plot([r['step'] for r in va],[r['pwm_L1'] for r in va],color=col,marker='.',ms=4)
  u=min(va,key=lambda t:t['pwm_L1'])
  ax[1].scatter(u['step'],u['pwm_L1'],s=34,edgecolor=col,facecolor='white',zorder=4)
  if j==0:ax[2].plot(x,[r['lr']*1e5 for r in tr],color='#427061')
  print(g, u['step'],u['pwm_L1'],loss[-172:].mean())
for a,l in zip(ax,['Flow MSE','Dev PWM MAE','LR (×10⁻⁵)']):
 a.set_ylabel(l);a.grid(alpha=.17);a.spines[['top','right']].set_visible(False)
 for i in range(1,N):a.axvline(860*i,linestyle='--',color='.55',lw=.9)
 a.set_xlim(0,860*N);a.set_xticks(np.arange(0,860*N+1,172))
ax[0].legend(frameon=False,ncol=2)
ax[1].axvspan(750,860,color='#888888',alpha=.16)
ax[-1].set_xlabel('Scheduled update')
fig.savefig(out/'phase.pdf')
