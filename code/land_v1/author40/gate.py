import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import hashlib,json
a=Path("author40")
p=json.loads((a/'protocol.json').read_bytes())
def sha(f):
 with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else block(fp)
def block(fp):
 h=hashlib.sha256()
 for b in iter(lambda:fp.read(8388608),b''):h.update(b)
 return h.hexdigest()
assert sha(a/'protocol.json')==sha(Path('nav40/protocol.json'))
assert sha(a/'ros_gr00t_bridge.py')==p['bridge_sha256']
for i,v in p['scenes'].items():
 for f,h in v.items():assert sha(a/'scenes'/i/f)==h
assert len(p['scenes'])==40
for f in Path('nav40/live').glob('*/19/accepted.json'):
 assert json.loads(f.read_bytes())['sha256']==p['scenes']['19']['lake.scn']
assert len(list(Path('nav40/live').glob('*/19/accepted.json')))==10
r=resources.U0_FINAL
parts=sorted(set(json.loads((r/'model.safetensors.index.json').read_bytes())['weight_map'].values()))
assert len(parts)==2
files={i:sha(r/i) for i in parts+['config.json','model.safetensors.index.json','experiment_cfg/metadata.json']}
doc=dict(groups={'author-U0':dict(model='u0_final',files=files,denoising=4,seed='torch.manual_seed(42+episode), native CUDA sampling')},protocol_sha256=sha(a/'protocol.json'))
out=a/'training_verified.json'
if out.exists():assert json.loads(out.read_bytes())==doc
else:out.write_text(json.dumps(doc,indent=2))
print('verified author U0 and 40 shared scenes')
