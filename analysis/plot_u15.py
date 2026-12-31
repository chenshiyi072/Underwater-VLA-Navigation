import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np,csv,json
from pathlib import Path as P
def rows(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
cases=rows('results600/cases.csv')
names={r['source_id']:r['group'] for r in rows('results600/group_names.csv')}
fig,ax=plt.subplots(1,2,figsize=(9.3,2.48),layout='constrained')
for g,c in [('nav-u0-07','#b55121'),('nav-u0-08','#136681')]:
 d=P('data')/g
 tr,va=[[json.loads(l) for l in (d/f).read_bytes().splitlines()] for f in ['train.jsonl','val.jsonl']]
 ax[0].plot([r['step'] for r in tr[49:]],np.convolve([r['loss'] for r in tr],np.ones(50)/50,'valid'),c=c,lw=1.5,label=names[g])
 x=[r['step'] for r in va];y=[r['pwm_L1'] for r in va];i=np.argmin(y)
 ax[1].plot(x,y,'o-',ms=3,c=c)
 ax[1].scatter(x[i],y[i],s=46,facecolors='white',edgecolors=c,zorder=5)
 ax[1].axhline(json.loads((d/'replay.json').read_text())['pwm_L1'],ls='--',color=c,lw=.9)
for a,l in zip(ax,['Training loss (50 steps)','Dev PWM MAE']):
 a.set_ylabel(l);a.set_xticks(range(1720,2581,172));a.set_xlim(1695,2610);a.grid(alpha=.16);a.spines[['top','right']].set_visible(False)
ax[0].legend(fontsize=8,frameon=False,loc='upper right')
fig.savefig('figures/u15loss.pdf')
fig,ax=plt.subplots(figsize=(9.3,1.65),layout='constrained')
labs=[names[g] for g in ['nav-u0-06','nav-u0-07','nav-u0-03','nav-u0-08','author-U0']]
a=[[int(x['success']) for x in sorted(cases,key=lambda t:int(t['episode'])) if x['group']==g] for g in labs]
ax.imshow(a,aspect='auto',interpolation='nearest',cmap=matplotlib.colors.ListedColormap(['#f5caab','#16677b']))
ax.set_yticks(range(5),labs,fontsize=9.5)
ax.set_xticks([0,4,9,14,19,24,29,34,39],[1,5,10,15,20,25,30,35,40])
for y in [1.5,3.5]:ax.axhline(y,lw=2,c='w')
ax.spines[:].set_visible(False)
fig.savefig('figures/u15cases.pdf')
