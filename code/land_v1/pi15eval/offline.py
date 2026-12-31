import os,sys,time,hashlib,json
from pathlib import Path
sys.path.insert(0,os.getcwd())
import numpy as np
from PIL import Image
import torch
from common import setup,wins,pace,land
area=Path('pi15eval')
def read(p):return json.loads(p.read_text())
def dump(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(p)
manifest=read(area/'training_verified.json')['groups']
doc=read(Path('NAV-01/split.json'))
task=doc['task']
class Policy:
    def __init__(self,name):
        self.name=name
        self.u0=name.startswith('nav-u0')
        self.buf={}
        setup()
        pace.tick=lambda *a:None
        root=Path(name)
        cfg=read(root/'config.json')
        self.cfg=cfg
        land.statistics=lambda:cfg['statistics']
        for i in doc['train']+doc['val']:wins[str(i)]=dict(task=task)
        sys.path.insert(0,str(root.resolve()))
        ckpt=root/'best.pt'
        assert ckpt.stat().st_mtime_ns==manifest[name]['mtime_ns']
        if self.u0:
            from nav_policy import U0Nav
            self.net=U0Nav(doc,self.raw,cfg)
            step=self.net.restore(ckpt)
        else:
            if name in ('NAV-01','nav-pi0.5-05'):import author_policy as ap
            else:import aug_policy as ap
            ap.raw=self.raw
            self.net=ap.AuthorPolicy('author_freeze')
            ck=torch.load(ckpt,weights_only=True,map_location='cpu',mmap=True)
            step=ck['step']
            weights=ck['weights']
            params={k:v for k,v in self.net.named_parameters() if v.requires_grad}
            assert weights.keys()==params.keys()
            with torch.no_grad():
                for k,v in params.items():v.copy_(weights[k])
            del weights,ck
        assert step==manifest[name]['best_step']
        self.net.mode(False)
        self.net.requires_grad_(False)
        self.net.aug_images=None
        keys=[f'{i}_{t}' for i,t in cfg['validation'][:4]]
        z=torch.randn(4,16,32,generator=torch.Generator().manual_seed(24680))
        a=self.predict(keys,z)
        ref=np.load(root/f'pred_{step:04}.npz')['prediction'][:4]
        print(name,'dev sanity max delta',abs(ref-a).max())
        np.testing.assert_allclose(a,ref,atol=1.e-6,rtol=1.e-5)
        self.buf.clear()
        if self.u0:
            self.net.states.clear()
            self.net.targets.clear()
        torch.cuda.empty_cache()
    def raw(self,key):
        k,t=key.split('_')
        if k not in self.buf:
            assert k.isdigit()
            self.buf[k]=np.load(Path('nav-u0-06/rgb' if self.name=='nav-u0-06' else 'NAV-01')/(k+'.npy'),mmap_mode='r')
        if self.name!='nav-u0-06':return self.buf[k][int(t)]
        from native_video import video
        return video(self.buf[k][int(t)])
    def set(self,tag,rgb,states):
        self.buf={tag:rgb}
        wins[tag]=dict(task=task)
        if self.u0:self.net.states={tag:states.astype(np.float32,copy=False)}
    @torch.no_grad()
    def predict(self,keys,z):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=not self.u0):
            pred=self.net.infer(self.net.prepare(keys,None),z.cuda()).float()
        a=pred.cpu().numpy()
        assert np.isfinite(a).all() and a.shape==(len(keys),16,13)
        return a
