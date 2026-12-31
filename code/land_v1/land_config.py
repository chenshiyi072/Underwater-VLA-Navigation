import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nav_paths as resources
import json,hashlib

run=Path(__file__).resolve().parent
if Path.cwd().resolve()!=run:
    raise RuntimeError('Run from the isolated land_v1 directory')
cfg=json.loads((run/'settings.json').read_text())
models=cfg['models']
paths={k:resources.model_dir(cfg)/v['local'] for k,v in models.items()}
def group(n):
    if not 1<=n<=18:raise ValueError(n)
    return ('oft','u0','pi')[(n-1)//6],(n-1)%6<3,('small','large','lora')[(n-1)%3]
def statistics():
    doc=json.loads((run/'land_stats.json').read_text())
    assert doc['split_sha256']==hashlib.sha256((run/'split.json').read_bytes()).hexdigest()
    return doc['action']
def groot_stats():
    return {name:{k:v[sl] for k,v in statistics().items()} for name,sl in [('joint_pos',slice(0,5)),('pwm',slice(5,13))]}
def require_model(k):
    p=paths[k]
    if k in ('oft','u0'):
        desc=json.loads((p.parent/(p.name+'.official.json')).read_text())
        assert desc['sha']==models[k]['revision']
        shards=set(json.loads((p/'model.safetensors.index.json').read_text())['weight_map'].values())
        files={f['rfilename']:f for f in desc['siblings']}
        if k=='oft':shards.add(models[k]['head'])
        for name in shards:
            assert (p/name).stat().st_size==files[name]['size']
    elif k=='pi':
        for f in json.loads((p.parents[1]/'pi05_base.json').read_text())['items']:
            assert (p/f['name'].split('/params/')[1]).stat().st_size==int(f['size'])
    return p
def adapt_head(head):
    import torch
    state=torch.load(str(require_model('oft')/models['oft']['head']),map_location='cpu',weights_only=True)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    target=head.state_dict()
    if set(state)!=set(target):
        raise ValueError(f'Unknown head architecture: {set(state)^set(target)}')
    reset={k for k,v in state.items() if v.shape!=target[k].shape}
    expected={'model.layer_norm1.weight','model.layer_norm1.bias','model.fc1.weight','model.fc2.weight','model.fc2.bias'}
    assert reset==expected,reset
    loaded={k:v for k,v in state.items() if k not in reset}
    missing,extra=head.load_state_dict(loaded,strict=False)
    assert set(missing)==reset and not extra
    print('OFT adapted',sorted(reset),'restored',len(loaded))
    return head
