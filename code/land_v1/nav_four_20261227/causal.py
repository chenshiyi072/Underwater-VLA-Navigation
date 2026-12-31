import os,sys,time,hashlib,json
from pathlib import Path
sys.path.insert(0,os.getcwd())
import numpy as np
from PIL import Image
import torch
from common import setup,wins,pace,land
area=Path('nav_four_20261227')
def read(p):return json.loads(p.read_text())
def dump(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(p)
manifest=read(Path('nav40/training_verified.json'))['groups']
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
            if name=='NAV-01':import author_policy as ap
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
            self.buf[k]=np.load(Path('NAV-01')/(k+'.npy'),mmap_mode='r')
        return self.buf[k][int(t)]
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
def cache():
    import av
    sys.path.insert(0,'../oft6_v1')
    from prepare import strata,arrays,base
    out=area/'cache'
    out.mkdir(exist_ok=True)
    ls=[r for r in strata('test') if r['scene']=='goto_charge_station']
    assert [r['episode_index'] for r in ls]==doc['test'] and len(ls)==30
    for r in ls:
        i=r['episode_index']
        file=out/f'{i}.npz'
        if file.exists():continue
        a,s=arrays('test',i)
        assert a.shape==(r['length'],13) and s.shape==(len(a),29) and r['tasks'][0]==task
        assert np.isfinite(a).all() and np.isfinite(s).all()
        x=np.empty((len(a),2,224,224,3),dtype=np.uint8)
        for j,view in enumerate(['ego','wrist']):
            path=base/'test'/f'videos/chunk-{i//1000:03}/observation.images.{view}/episode_{i:06}.mp4'
            with av.open(str(path)) as v:
                v.streams.video[0].thread_count=2
                for t,f in enumerate(v.decode(video=0)):
                    assert abs(float(f.time)-t/10)<.051
                    x[t,j]=np.asarray(f.to_image().resize((224,224),Image.Resampling.BICUBIC))
                assert t+1==len(a)
        with file.with_suffix('.part').open('wb') as f:np.savez(f,rgb=x,state=s,actions=a)
        file.with_suffix('.part').replace(file)
        print(i,len(a))
    dump(out/'index.json',ls)
def score(err):
    return dict(mae=float(np.abs(err).mean()),mse=float((err**2).mean()),rmse=float(np.sqrt((err**2).mean())))
def test(name,batch):
    d=area/'causal'/name
    d.mkdir(exist_ok=True,parents=True)
    policy=Policy(name)
    torch.cuda.reset_peak_memory_stats()
    errors=[]; valid=[]; latency=[]; episodes=[]; total=0
    for i in doc['test']:
        file=d/f'ep{i:02}.npz'
        if not file.exists():
            with np.load(area/'cache'/f'{i}.npz') as f:
                st=f['state'].copy()
                # At t the bridge only knows the last issued PWM. Never read a target into the policy.
                st[1:,5:13]=st[:-1,5:13].copy()
                st[0,5:13]=0
                policy.set('test',f['rgb'],st)
                act=f['actions']
            n=len(act)
            z=torch.randn(n,16,32,generator=torch.Generator().manual_seed(24680+i))
            lat=[]
            if i<10:
                for j in (0,n//2,n-1):
                    tic=time.perf_counter()
                    policy.predict([f'test_{j}'],z[j:j+1])
                    lat.append(time.perf_counter()-tic)
            pred=[]
            tic=time.perf_counter()
            for j in range(0,n,batch):
                keys=[f'test_{t}' for t in range(j,min(j+batch,n))]
                pred.append(policy.predict(keys,z[j:j+len(keys)]))
            elapsed=time.perf_counter()-tic
            with file.with_suffix('.part').open('wb') as f:
                np.savez(f,pred=np.concatenate(pred),actions=act,seconds=elapsed,latency=lat,seed=24680+i,
                    sha256=manifest[name]['sha256'],peak_MiB=torch.cuda.max_memory_allocated()/2**20,batch=batch)
            file.with_suffix('.part').replace(file)
        with np.load(file) as f:
            a,y=f['pred'],f['actions']
            assert str(f['sha256'])==manifest[name]['sha256']
            n=len(y)
            inds=np.arange(n)[:,None]+np.arange(16)
            err=a[:,:,5:].astype('float64')-y[inds.clip(max=n-1),5:]
            assert np.isfinite(err).all() and err.shape==(n,16,8)
            errors.append(err)
            valid.append(inds<n)
            latency.extend(f['latency'])
            total+=float(f['seconds'])
            episodes.append(dict(episode=i,frames=n,peak_MiB=float(f['peak_MiB']),batch=int(f['batch']),seconds=float(f['seconds']),**score(err)))
        print(name,i+1,episodes[-1],flush=True)
        dump(d/'progress.json',episodes)
    e=np.concatenate(errors)
    m=np.concatenate(valid)
    assert len(e)==4437 and len(latency)==30
    report=dict(group=name,sha256=manifest[name]['sha256'],frames=len(e),episodes=episodes,units='raw PWM [-1,1]',tail='repeat last',
        full=score(e),first=score(e[:,0]),valid_only=score(e[m]),horizon=[score(e[:,j]) for j in range(16)],
        channel=[score(e[:,:,j]) for j in range(8)],latency_s=latency,mean_s=float(np.mean(latency)),p95_s=float(np.percentile(latency,95)),
        hz=1/float(np.mean(latency)),batch_fps=len(e)/total,peak_MiB=max(x['peak_MiB'] for x in episodes))
    dump(d/'metrics.json',report)
    print('PASS',name,report['full'],report['hz'])
if __name__=='__main__':
    if sys.argv[1]=='cache':cache()
    else:test(sys.argv[1],int(sys.argv[2]))

