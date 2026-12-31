from pathlib import Path as P
import hashlib,json
a=P('nav40')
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
groups={}
for g in json.loads(P('../../nav40/groups.json').read_text()):
    w=P(g)/'best.pt';b=read(P(g)/'best.json')
    assert (P(g)/f"pred_{b['step']:04}.npz").exists()
    groups[g]=dict(best_step=b['step'],pwm_L1=b['pwm_L1'],bytes=w.stat().st_size,sha256=sha(w),mtime_ns=w.stat().st_mtime_ns)
assert len(groups)==10
f=a/'training_verified.json'
doc=dict(groups=groups,verified=True,protocol_sha256=sha(a/'protocol.json'))
if f.exists():assert doc==read(f)
else:f.write_text(json.dumps(doc,indent=2))
