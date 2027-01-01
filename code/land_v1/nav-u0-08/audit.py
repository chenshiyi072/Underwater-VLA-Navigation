"""CPU-only audit. No torch import, policy construction, inference or updates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import json, math, random, hashlib
import numpy as np
import pyarrow.parquet as pq
out=Path(__file__).resolve().parent
root=out.parent
ref=root/'NAV-01'
ds=resources.USIM/'train'
def read(p):return json.loads(p.read_text())
def load_data():
    doc=read(ref/'split.json')
    assert (len(doc['train']),len(doc['val']),len(doc['test']))==(80,20,30)
    assert set(doc['train']).isdisjoint(doc['val'])
    acts=dict(np.load(ref/'actions.npz'))
    states,labels={},{}
    for i in doc['train']+doc['val']:
        k=str(i)
        table=pq.read_table(ds/f'data/chunk-{i//1000:03}/episode_{i:06}.parquet',columns=['observation.state','target_pos','action'],use_threads=False)
        s,t,a=[np.array(c.combine_chunks().values).reshape(len(table),-1).astype('float32') for c in table.columns]
        assert np.isfinite(s).all() and np.isfinite(t).all() and np.isfinite(a).all()
        assert s.shape==(len(a),29) and t.shape==(len(a),6) and a.shape[1]==13 and np.array_equal(a,acts[k])
        im=np.load(ref/f'{k}.npy',mmap_mode='r')
        assert im.shape==(len(a),2,224,224,3) and im.dtype==np.uint8
        states[k]=s
        if i in doc['train']:labels[k]=t
    tg=np.concatenate(list(labels.values()))
    lo,hi=tg.min(0),tg.max(0)
    assert len(tg)==10965 and np.all(hi>lo)
    labels={k:2*(v-lo)/(hi-lo)-1 for k,v in labels.items()}
    return states,labels,dict(min=lo.tolist(),max=hi.tolist())
def audit():
    settings=read(root/'settings.json')
    origin=settings['models']['u0']
    assert origin['model']=='nvidia/GR00T-N1.5-3B' and origin['embodiment_id']==31
    base=resources.model_dir(settings)/origin['local']
    assert origin['local']=='GR00T-N1.5-3B'
    official=read(base.parent/(base.name+'.official.json'))
    assert official['sha']==origin['revision']=='869830fc749c35f34771aa5209f923ac57e4564e'
    files={r['rfilename']:r for r in official['siblings']}
    idx=read(base/'model.safetensors.index.json')['weight_map']
    assert len(set(idx.values()))==3
    tensors={}
    for file in sorted(set(idx.values())):
        path=base/file
        assert path.stat().st_size==files[file]['size']
        with path.open('rb') as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for k,v in header.items():
            if k=='__metadata__':continue
            assert idx[k]==file
            tensors[k]=math.prod(v['shape'])
    assert set(tensors)==set(idx)
    total=sum(tensors.values())
    frozen=sum(v for k,v in tensors.items() if '.language_model.' in k)
    cat=sum(v for k,v in tensors.items() if k.startswith(('action_head.state_encoder.','action_head.action_encoder.','action_head.action_decoder.')))
    cap=sum((a*b*c+b) for a,b,c in [(2048,1024,3),(1024,512,3),(512,256,1),(256,1,1),(512,256,1),(256,128,1),(128,6,1)])+2*(1024+512)
    trainable=total-frozen-cat*31//32+cap
    assert total==2724163520 and frozen==1225315328
    states,targets,target_stats=load_data()
    doc=read(ref/'split.json')
    pi=read(root/'nav-pi0.5-2/config.json')
    baseline=read(ref/'config.json')
    assert dict(baseline,group='nav-pi0.5-2',augmentation=True)==pi
    prior_aug=(root/'nav-pi0.5-2/augment.py').read_text()
    assert (root/'nav-u0-03/augment.py').read_text().split('base=')[0]==prior_aug.split('base=')[0]
    assert (root/'nav-u0-03/augment.py').read_text().split('x=get(base[0])')[1]==prior_aug.split('x=get(base[0])')[1]
    windows=[[str(i),j] for i in doc['train'] for j in range(len(states[str(i)]))]
    prior=[json.loads(r)['windows'] for r in (ref/'train.jsonl').read_text().splitlines()]
    assert len(prior)==860 and len(windows)==10965
    schedule=read(root/'nav_u0_10ep_batches.json')
    assert len(schedule)==1720 and schedule[:860]==prior
    for e in range(10):
        row=windows.copy()
        random.Random(42+e).shuffle(row)
        assert [row[i:i+64] for i in range(0,len(row),64)]==schedule[e*172:(e+1)*172]
    assert all(int(i) in doc['val'] and i not in targets and 0<=t<len(states[i]) for i,t in pi['validation'])
    assert len(pi['validation'])==20
    assert pi['statistics']['min'][:5]==pi['statistics']['max'][:5]==[0]*5
    config=dict(pi,epochs=10,warmup=86,total_steps=1720,warmup_ratio=0.05,group=out.name,initialization=origin,variant='u0_visual_dit_cap',trainable=trainable,
       base_parameters=total,language_frozen=frozen,cap_parameters=cap,target_weight=1.,target_statistics=target_stats,
       id31_only=True,denoising=4,action_horizon=16,action_dim=13,weight_decay=.01,
       augmentation=out.name=='nav-u0-04',
       augmentation_source='nav-pi0.5-2 / u0-openpi, same seed, uint8 conversion for Eagle' if out.name=='nav-u0-04' else None,
       tune_llm=False,tune_visual=True,tune_projector=True,tune_diffusion_model=True,
       split_sha256=hashlib.sha256((ref/'split.json').read_bytes()).hexdigest())
    reference=read(root/('nav-u0-01' if out.name=='nav-u0-08' else 'nav-u0-02')/'config.json')
    assert config==dict(reference,epochs=10,warmup=86,total_steps=1720,warmup_ratio=0.05,group=out.name)
    return config
if __name__=='__main__':
    cfg=audit()
    # audit() reconstructs the ten-epoch parent configuration, not the resume plan.
    plan = read(out/'plan.json')
    if plan['source_group'] != 'nav-u0-03' or plan['epochs'] != 15:
        raise ValueError('Unexpected resume plan')
    if cfg != dict(read(root/plan['source_group']/'config.json'), group=out.name):
        raise ValueError('Parent configuration mismatch')
    print({k:cfg[k] for k in ('trainable','base_parameters','language_frozen','cap_parameters','epochs','effective','lr','ema')})
    print('Checked headers, states, actions, targets, image cache shapes, split and 1720 sampling batches. No model execution.')

