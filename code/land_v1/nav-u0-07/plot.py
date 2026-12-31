from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
def read(name):
 return [json.loads(line) for line in (p/name).read_text().splitlines()]
tr=read('train.jsonl')
va=read('val.jsonl') if (p/'val.jsonl').exists() else []
fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
fig.suptitle('U0_nativeAugPh_CAP_epoch15_resume   /   native U0 augmentation  /  Go to the charge station     |     U0 + CAP   EMA 0.98')
for ax,(rows,key,title) in zip(axes.flat,[(tr,'loss','Training loss'),(tr,'lr','Learning rate'),(va,'pwm_L1','Development PWM L1'),(va,'pwm_MSE','Development PWM MSE')]):
 ax.plot([r['step'] for r in rows],[r[key] for r in rows],color='#126988',marker='.' if len(rows)<50 else None)
 if key=='loss':
  ax.lines[0].set_label('Total')
  for k,l in [('action_mse','Action'),('target_mse','Target')]:
   ax.plot([r['step'] for r in rows],[r[k] for r in rows],label=l,alpha=.8)
 ax.set(title=title,xlabel='Optimizer step')
 ax.grid(alpha=.2)
 if va:
  best=min(va,key=lambda r:r['pwm_L1'])
  ax.axvline(best['step'],color='#d46132',ls='--',label=f"Best step {best['step']}")
  ax.legend()
fig.savefig(p/'curves.png',dpi=160)
fig.savefig(p/'curves.pdf')
