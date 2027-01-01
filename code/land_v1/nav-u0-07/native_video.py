import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import json,torch,numpy as np,hashlib,inspect
from functools import lru_cache
from gr00t.experiment.data_config import U0botDataConfig
from gr00t.data.schema import DatasetMetadata
from PIL import Image
out=Path(__file__).resolve().parent
keys=['video.ego','video.wrist']
@lru_cache(None)
def pipeline(train):
    cfg=U0botDataConfig()
    assert cfg.video_keys==keys
    ops=cfg.transform().transforms[:5]
    assert [type(t).__name__ for t in ops]=='VideoToTensor VideoCrop VideoResize VideoColorJitter VideoToNumpy'.split()
    md=DatasetMetadata.model_validate(json.loads((resources.U0_FINAL/'experiment_cfg/metadata.json').read_text())['new_embodiment'])
    for t in ops:
        assert t.backend=='torchvision'
        t.set_metadata(md)
        if not train:t.eval()
        assert t.training==train
    assert ops[1].scale==.95 and ops[1].width==320 and ops[1].height==240
    return ops
def video(pair,seed=None):
    assert pair.shape==(2,240,320,3) and pair.dtype==np.uint8
    a={k:x[None].copy() for k,x in zip(keys,pair)}
    with torch.random.fork_rng(devices=[]):
        if seed is not None:torch.random.default_generator.manual_seed(seed)
        for t in pipeline(seed is not None):a=t.apply(a)
    y=np.stack([a[k][0] for k in keys])
    assert y.shape==(2,224,224,3) and y.dtype==np.uint8
    return np.ascontiguousarray(y)
def augmented(step,batch,frames):
    return np.stack([video(frames[i][t],42000000+step*64+j) for j,(i,t) in enumerate(batch)])
if __name__=='__main__':
    batch=json.loads((out.parent/'nav_u0_10ep_batches.json').read_text())[0]
    frames={i:np.load(out/'rgb'/f'{i}.npy',mmap_mode='r') for i,t in batch}
    i,t=batch[0]
    x=frames[i][t]
    rng=torch.get_rng_state()
    a=augmented(1,batch,frames)
    b=video(x)
    assert np.array_equal(b,video(x)) and np.array_equal(a[0],video(x,42000064))
    twin=video(x[[0,0]],42)
    assert np.array_equal(*twin) and torch.equal(rng,torch.get_rng_state())
    for name,y in zip(['input','train','eval'],[x,a[0],b]):
        Image.fromarray(np.hstack(y)).save(out/(name+'.png'))
    files=[Path(inspect.getfile(c)) for c in [U0botDataConfig,type(pipeline(True)[0])]]+[Path(__file__),out.parent/'nav-u0-06/cache.py']
    doc=dict(sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},first_step_sha256=hashlib.sha256(a).hexdigest(),seed='42000000+64*step+slot',train=[str(t.train_transform) for t in pipeline(True)],eval=[str(t.eval_transform) for t in pipeline(False)])
    (out/'augmentation.json').write_text(json.dumps(doc,indent=2))
