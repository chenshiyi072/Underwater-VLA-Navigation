import sys,socket,os
sys.path.insert(0,os.getcwd())
from common import *
import sys,gc
name=sys.argv[1]
test='--check' in sys.argv
fam={'nav-pi0.5-06':'pi','T22':'oft','T23':'u0'}[name]
out=Path(name)
out.mkdir(exist_ok=True)
src=Path('NAV-01')
assert (src/'ready').exists()
doc=json.load(open(src/'split.json'))
data=dict(np.load(src/'actions.npz'))
frames={k:np.load(src/(k+'.npy'),mmap_mode='r') for k in data}
train=[(str(i),j) for i in doc['train'] for j in range(len(data[str(i)]))]
val=[(str(i),wins[str(i)]['times'][0]) for i in doc['val']]
assert all(0<=t<len(data[i]) for i,t in val)
assert len(train)==10965 and len(val)==20
stats={k:doc[k] for k in ['q01','q99']}
x=np.concatenate([data[str(i)] for i in doc['train']])
stats.update(min=x.min(0).tolist(),max=x.max(0).tolist())
land.statistics=lambda:stats
for i in data:wins[i]=dict(task=doc['task'])
def raw(key):
 i,t=key.split('_')
 return frames[i][int(t)]
setup()
if fam=='pi':
 import aug_policy as ap
 ap.raw=raw
 model=ap.AuthorPolicy('author_freeze')
else:
 from online21 import create
 model=create(fam,doc,raw)
def inputs(batch):
 keys=[i+'_'+str(t) for i,t in batch]
 y=torch.tensor(np.stack([data[i][np.minimum(np.arange(t,t+16),len(data[i])-1)] for i,t in batch]),device='cuda')
 return keys,y
P={k:p for k,p in model.named_parameters() if p.requires_grad}
n=sum(p.numel() for p in P.values())
assert n==dict(pi=844902160,oft=254476301,u0=838971392)[fam],n
print(name,n,torch.cuda.memory_allocated()/2**30)
base_lr=5e-5 if fam=='pi' else 5e-6
meta=dict(group=name,initialization=land.models[fam],trainable=n,variant=dict(pi='author_freeze',oft='lora',u0='large')[fam],epochs=5,steps_per_epoch=172,seed=42,batch=4,effective=64,patience=None,augmentation=True,schedule="cosine",selection="pwm_L1",validate_every=50,noise_seed=24680,ema=.98,lr=base_lr,optimizer='AdamW FP32 CPU states',warmup=43,clip=1.,stride=1,tail='repeat last',validation=val,statistics=stats)
expected=json.load(open(src/'config.json'))
expected.update(group=name,augmentation=True)
assert json.loads(json.dumps(meta))==expected
assert not test
sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
sock.settimeout(180)
sock.connect(str(out/'augment.sock'))
def transformed(step,batch):
    sock.sendall((json.dumps([step,batch])+chr(10)).encode())
    result=np.empty((len(batch),2,224,224,3),dtype=np.float32)
    buf=memoryview(result).cast('B')
    while buf:
        size=sock.recv_into(buf)
        if size==0:raise RuntimeError('augmentation worker disconnected')
        buf=buf[size:]
    if step==1721:
        assert hashlib.sha256(result).hexdigest()==json.load(open(out/'augmentation.json'))['first_step_sha256']
    return result
assert name=='nav-pi0.5-06' and not test and not (out/'train.jsonl').exists()
parent=Path('nav-pi0.5-04')
prior=json.loads((parent/'config.json').read_text())
assert json.loads(json.dumps(meta))==dict({k:prior[k] for k in meta},group=name,epochs=5)
gate=json.loads((out/'plan.json').read_text())
ck=load(parent/'best.pt')
origin=ck['step']
assert origin==1610 and set(ck['weights'])==set(P)
with torch.no_grad():
 for k,p in P.items():p.copy_(ck['weights'][k])
del ck
meta.update(gate)
dump(out/'config.json',meta)
schedule=json.loads(Path('pi15_batches.json').read_text())
lr={k:(1e-4 if fam=='oft' and k.endswith(('.A.weight','.B.weight')) else 3e-6 if fam=='u0' and 'action_decoder' not in k else base_lr) for k in P}
step=1720; stale=0;best=ref=float('inf')
def init(k,p):
 v=p.detach().float().cpu().contiguous()
 return [torch.zeros_like(v),torch.zeros_like(v),v]
S={k:init(k,p) for k,p in P.items()}
@torch.no_grad()
def update():
 norm=nn.utils.clip_grad_norm_(list(P.values()),1.,error_if_nonfinite=True,foreach=False).item()
 for k,p in P.items():
    assert p.grad is not None,k
    rate=lr[k]*factor(step-1720)
    m,v,e=S[k]
    # Chunk on leading dimension for noncontiguous projection weights.
    size=max(1,8000000//max(1,p.numel()//p.shape[0]))
    for i in range(0,p.size(0),size):
        sl=slice(i,i+size)
        w=p[sl].float()
        g=p.grad[sl].float()
        a=m[sl].cuda();b=v[sl].cuda()
        a.lerp_(g,.1);b.mul_(.999).addcmul_(g,g,value=.001)
        w.mul_(1-rate*.01).addcdiv_(a,b.sqrt().div_(math.sqrt(1-.999**(step-1720))).add_(1e-8),value=-rate/(1-.9**(step-1720)))
        m[sl].copy_(a);v[sl].copy_(b);p[sl].copy_(w)
        e[sl].lerp_(w.cpu(),.02)
    p.grad=None
 return norm
def log(file,d):
 with (out/file).open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n')
@torch.no_grad()
def swap():
 for k,p in P.items():
    e=S[k][2]
    w=p.cpu()
    p.copy_(e);e.copy_(w)
@torch.no_grad()
def validate():
 model.mode(False)
 lo,hi=[torch.tensor(doc[k],device='cuda') for k in ('q01','q99')]
 y0=[];a0=[]
 rng=torch.Generator().manual_seed(24680)
 for j in range(0,len(val),4):
    keys,y=inputs(val[j:j+4])
    with torch.autocast('cuda',dtype=bf):
        pred=model.infer(model.prepare(keys,None),torch.randn(len(keys),16,32,generator=rng).cuda()).float()
    a0.append(pred);y0.append(y)
 a=torch.cat(a0);y=torch.cat(y0)
 err=(2*(a-lo)/(hi-lo+1e-6)-1)-(2*(y-lo)/(hi-lo+1e-6)-1).clamp(-1,1)
 assert torch.isfinite(err).all()
 delta=(a-y)[:,0].abs()
 if not test:np.savez(out/f'pred_{step:04}.npz',prediction=a.cpu().numpy(),truth=y.cpu().numpy())
 return dict(step=step,pwm_L1=err[:,:,5:].abs().mean().item(),pwm_MSE=err[:,:,5:].square().mean().item(),chunk_L1=err.abs().mean().item(),chunk_MSE=err.square().mean().item(),first_L1=err[:,0].abs().mean().item(),first_MSE=err[:,0].square().mean().item(),joint_MAE=delta[:,:5].mean().item(),pwm_MAE=delta[:,5:].mean().item(),by_episode=err.abs().mean((1,2)).tolist())
def factor(t):
 return t/43 if t<=43 else .5*(1+math.cos(math.pi*(t-43)/817))
pace.tick=lambda:None
pace.start()
start=time.time()
model.aug_images=None
begin=validate()
with np.load(out/'pred_1720.npz') as z,np.load(parent/f'pred_{origin:04}.npz') as ref:
 np.testing.assert_array_equal(z['truth'],ref['truth'])
 np.testing.assert_allclose(z['prediction'],ref['prediction'],atol=1e-6,rtol=1e-5)
 begin.update(source_step=origin,max_abs=float(abs(z['prediction']-ref['prediction']).max()))
assert abs(begin['pwm_L1']-gate['source_pwm_L1'])<1e-6
dump(out/'replay.json',begin)
print('verified warm start',origin,begin['max_abs'])
start=time.time()
for epoch in range(10,15):
 order=train.copy();random.Random(42+epoch).shuffle(order)
 for offset in range(0,len(order),64):
    num=172*epoch+offset//64+1
    if num<=step:continue
    step=num
    torch.manual_seed(420000+step)
    batch=order[offset:offset+64]
    assert [list(x) for x in batch]==schedule[step-1]
    model.mode(True)
    losses=[];tic=time.time()
    images=transformed(step,batch)
    for j in range(0,len(batch),4):
        keys,y=inputs(batch[j:j+4])
        model.expected_keys=[i+'_'+str(t) for i,t in batch[j:j+4]]
        model.aug_images=images[j:j+4]
        with torch.autocast('cuda',dtype=bf):
            ctx=model.prepare(keys,None)
            loss=model.loss(ctx,y,torch.randn(len(keys),16,32,device='cuda'),torch.rand(len(keys),device='cuda').pow(1/1.5))
        assert torch.isfinite(loss)
        (loss*(len(keys)/len(batch))).backward()
        losses.append(loss.item())
        del ctx,loss
        pace.tick()
        if step==1721:print('micro',j+len(keys),losses[-1],round(torch.cuda.max_memory_allocated()/2**20))
    model.aug_images=None
    del images
    gn=update()
    row=dict(step=step,local_step=step-1720,epoch=epoch+1,loss=float(np.average(losses,weights=[len(batch[i:i+4]) for i in range(0,len(batch),4)])),grad_norm=gn,lr=base_lr*factor(step-1720),lr_factor=factor(step-1720),seconds=time.time()-tic,peak_MiB=torch.cuda.max_memory_allocated()/2**20,elapsed=time.time()-start)
    print(row)
    if not test:log('train.jsonl',dict(row,windows=batch))
    if test or (step-1720)%50==0 or step%172==0:
        swap()
        h=validate()
        swap()
        score=h['pwm_L1']
        print('val',step,score)
        if test:sys.exit(0)
        if score<best:
            best=score
            save(out/'best.pt',dict(meta=meta,step=step,weights={k:s[2] for k,s in S.items()}))
            dump(out/'best.json',h)
        log('val.jsonl',h)
        import subprocess
        subprocess.run([sys.executable,str(out/'plot.py')],check=True)
sock.close()
assert step==2580
save(out/'last.pt',dict(meta=meta,step=step,weights={k:s[2] for k,s in S.items()}))
dump(out/'last.json',h)
dump(out/'done.json',dict(step=step,best=best))
