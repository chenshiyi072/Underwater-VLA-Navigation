from pathlib import Path as P
import hashlib,json
a=P('pi15eval')
read=lambda f:json.loads(f.read_text())
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as t:
  for b in iter(lambda:t.read(8388608),b''):h.update(b)
 return h.hexdigest()
p=read(a/'protocol.json')
assert len(p['scenes'])==40 and sha(a/'ros_gr00t_bridge.py')==p['bridge_sha256']
for i,v in p['scenes'].items():
 for f,h in v.items():assert sha(a/'scenes'/i/f)==h
assert sha(a/'protocol.json')==sha(P('nav40/protocol.json'))
groups={}
for i in [5,6]:
 g=f'nav-pi0.5-0{i}'
 q=P(g);v=read(q/'verify15.json');w=q/'best.pt';b=read(q/'best.json')
 c=read(q/'config.json');item=v['weights']['best']
 assert c['augmentation']==(i==6) and c['epochs']==15 and v['new_steps']==860 and v['validations']==22
 assert v['group']==g and b['step']==item['step'] and b['pwm_L1']==item['pwm_L1']
 assert sha(w)==item['sha256'] and (q/f"pred_{b['step']:04}.npz").exists()
 groups[g]=dict(item,best_step=b['step'],bytes=w.stat().st_size,mtime_ns=w.stat().st_mtime_ns,augmentation=c['augmentation'])
f=a/'training_verified.json'
doc=dict(groups=groups,verified=True,protocol_sha256=sha(a/'protocol.json'))
if f.exists():assert doc==read(f)
else:f.write_text(json.dumps(doc,indent=2))
