names={'P1': 'Pi0.5_originPh_epoch5', 'P2': 'Pi0.5_augPh_epoch5', 'P3': 'Pi0.5_originPh_epoch10_resume', 'P4': 'Pi0.5_augPh_epoch10_resume', 'U1': 'U0_originPh_CAP_epoch5', 'U2': 'U0_augPh_CAP_epoch5', 'U3': 'U0_originPh_CAP_epoch10', 'U4': 'U0_augPh_CAP_epoch10', 'U5': 'U0_originPh_noCAP_epoch10', 'U6': 'U0_nativeAugPh_CAP_epoch10', 'A': 'U0_authorUnderwater_direct'}
import numpy as np,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
p=Path('nav40/analysis')
d=Path('data')
out=Path('figures');out.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_bytes())
lines=lambda f:[json.loads(x) for x in f.read_bytes().splitlines()]
table=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig')))
groups={k:x for k,x in zip('P1 P2 U1 U2 P3 P4 U3 U4 U5 U6'.split(),table(p/'summary.csv'))}
order='P1 P2 P3 P4 U1 U2 U3 U4 U5 U6'.split()
c=['#145c78','#d76a32','#298669','#845986']
colors=dict(zip(order,[c[j] for j in [0,1,0,1,0,1,0,1,3,2]]))
def finish(fig,name):
 fig.tight_layout(pad=.5);fig.savefig(out/(name+'.pdf'));plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(8.6,3.8))
offline=[];runs=[]
for k in order:
 r=groups[k];root=d/r['group']
 v=lines(root/'val.jsonl');tr=lines(root/'train.jsonl')
 assert min(v,key=lambda z:z['pwm_L1'])['step']==int(r['step'])
 lo,hi=[np.array(read(d/'split.json')[i],np.float32) for i in ['q01','q99']]
 norm=lambda x:2*(x-lo)/(hi-lo+1e-6)-1
 for t in v:
  x=np.load(root/('pred_%04d.npz'%t['step']))
  err=np.abs(norm(x['prediction'])-norm(x['truth']).clip(-1,1))[:,:,5:].mean()
  assert abs(err-t['pwm_L1'])<1e-5
 runs.append([k,len(tr),len(v),round(sum(t['seconds'] for t in tr)/3600,3),tr[-1]['step'],v[-1]['pwm_L1']])
 a=ax[int(k.startswith('U'))]
 a.plot([t['step'] for t in v],[t['pwm_L1'] for t in v],label=names[k],color=colors[k],ls='--' if k in ('U1','U2','P1','P2') else '-',lw=1.35)
 a.scatter(int(r['step']),float(r['dev']),color=colors[k],s=26,zorder=3,edgecolors='white',linewidth=.55)
 if k in ['P1','P2','U1','U2']:
  allerr=[]
  for i,f in enumerate(sorted(root.glob('ep*.npz'))):
   x=np.load(f)
   assert str(x['sha256'])==read(Path('nav40/training_verified.json'))['groups'][r['group']]['sha256']
   y=x['actions'][:,5:];n=len(y)
   tgt=y[np.minimum(np.arange(n)[:,None]+np.arange(16),n-1)]
   hold=np.vstack((np.zeros_like(y[:1]),y[:-1]))[:,None,:]
   allerr.append(np.abs(np.stack((x['pred'][:,:,5:]-tgt,hold-tgt,tgt),axis=1)))
  e=np.concatenate(allerr)
  assert len(allerr)==30 and len(e)==4437
  offline.append([k,*e.mean((0,2,3)),*e[:,:,0].mean((0,2)),*e[:,:,-1].mean((0,2))])
for a in ax:
 a.set(xlabel='Optimizer step',ylabel='Dev PWM MAE (normalized)',xticks=[0,430,860,1290,1720]);a.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=1,fontsize=8.6,labelspacing=.15,frameon=False);a.grid(alpha=.18)
finish(fig,'dev')
for f,head,values in [('offline','id mae hold zero first first_hold first_zero last last_hold last_zero',offline),('training','id steps checks step_hours last_step final_dev',runs)]:
 with (p/(f+'.csv')).open('w',newline='') as fp:
  w=csv.writer(fp);w.writerow(head.split());w.writerows(values)
 print(values)
fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.3),gridspec_kw={'width_ratios':[1,1.8]})
matrix=[]
for i,k in enumerate(order):
 r=groups[k];rate,lo,hi=[100*float(r[j]) for j in ['rate','low','high']]
 a.errorbar(rate,i,xerr=[[rate-lo],[hi-rate]],fmt='o',capsize=3,color=colors[k])
 matrix.append([int(x['success']) for x in table(p/'cases.csv') if x['group']==r['group']])
a.set(yticks=range(10),yticklabels=[names[k] for k in order],ylim=(9.5,-.5),xlim=(30,101),xlabel='Success (%)');a.grid(axis='x',alpha=.2)
b.imshow(matrix,aspect='auto',interpolation='nearest',cmap=matplotlib.colors.ListedColormap(['#f5caab','#16677b']))
b.set(yticks=range(10),yticklabels=[],xticks=[0,4,9,14,19,24,29,34,39],xticklabels=[1,5,10,15,20,25,30,35,40],xlabel='Scene ID')
finish(fig,'success')
fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.5))
for k,color in zip(['U3','U4','U5','U6'],c):
 case=Path('nav40/live')/groups[k]['group']/'5'
 t=lines(case/str(read(case/'accepted.json')['attempt'])/'trace.jsonl')
 x,y,z=np.array([r['xyz'] for r in t]).T
 print(k,t[0]['distance'],min(r['distance'] for r in t),t[-1]['distance'],t[-1]['wall'],x[-1],y[-1],z[-1])
 a.plot(x,y,label=names[k],color=color);b.plot([r['wall'] for r in t],[r['distance'] for r in t],color=color,label=names[k])
a.scatter(x[0],y[0],marker='o',s=25,c='black');a.add_patch(plt.Circle((0,-6),1,fc='#bbbbbb',ec='k'));a.set(xlabel='East / y-independent x (m)',ylabel='y (m)',xlim=(-8,8),ylim=(-10,7));a.set_xlabel('x (m)');a.set_aspect('equal')
b.axhline(1,ls=':',color='black');b.set(xlabel='Wall time (s)',ylabel='3D distance (m)',yscale='log');b.legend(loc="lower center",bbox_to_anchor=(.5,1),fontsize=9,frameon=False)
for j in (a,b):j.grid(alpha=.18)
finish(fig,'case')
fig,axes=plt.subplots(3,1,figsize=(5,5))
for ax,n,l in zip(axes,['input','train','eval'],['Raw','Train','Eval']):
 ax.imshow(Image.open(d/(n+'.png')),aspect='equal');ax.set_ylabel(l);ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
finish(fig,'views')
