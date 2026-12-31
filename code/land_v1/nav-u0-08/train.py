import sys,socket,os
if __name__!='__main__' or sys.argv[1:]!=['--train']:
    raise SystemExit('Manual training only. For CPU-only checks use audit.py.')
sys.path.insert(1,os.getcwd())
from common import *
from audit import audit
from nav_policy import U0Nav
out=Path('nav-u0-08')
assert not any((out/x).exists() for x in ['train.jsonl','best.pt','done.json'])
meta=json.loads((out/'plan.json').read_text())
parent=Path(meta['source_group'])
assert audit()==dict(json.loads((parent/'config.json').read_text()),group=out.name)
assert meta['trainable']==1201508455 and meta['target_weight']==1 and meta['warmup']==43
weightdir=Path('u15weights')/out.name
assert (weightdir.parent/'location.txt').read_text().strip()=='u15'
with (parent/'best.pt').open('rb') as f:
 h=hashlib.sha256()
 for buf in iter(lambda:f.read(8388608),b''):h.update(buf)
 assert h.hexdigest()==meta['source_sha256']
base_lr=meta['lr']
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
assert meta["statistics"]==stats and [list(v) for v in val]==meta["validation"]
def raw(key):
 i,t=key.split('_')
 return frames[i][int(t)]
setup()
model=U0Nav(doc,raw,meta)
def inputs(batch):
 keys=[i+'_'+str(t) for i,t in batch]
 y=torch.tensor(np.stack([data[i][np.minimum(np.arange(t,t+16),len(data[i])-1)] for i,t in batch]),device='cuda')
 return keys,y
P={k:p for k,p in model.named_parameters() if p.requires_grad}
n=sum(p.numel() for p in P.values())
assert n==meta['trainable'],n
print(out,n,torch.cuda.memory_allocated()/2**30)
frozen=[k for k,p in model.named_parameters() if not p.requires_grad]
assert frozen and all(k.startswith('backbone.eagle_model.language_model.') for k in frozen)
assert not any('language_model' in k for k in P)
checks={k:hashlib.sha256(p.detach().flatten()[:128].float().cpu().numpy().tobytes()).hexdigest() for k,p in model.named_parameters()}
assert checks==json.load(open('nav-u0-01/initial.json'))['sample']
dump(out/'initial.json',dict(trainable=n,frozen=frozen,sample=checks))
if meta['augmentation']:
    assert checks==json.load(open('nav-u0-03/initial.json'))['sample']
print('verified language freeze, CAP, visual, projector, DiT; augmentation',meta['augmentation'])
sock=None
if meta['augmentation']:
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
dump(out/'config.json',meta)
assert model.restore(parent/'best.pt')==meta['source_step']
step=1720
best=float('inf')
# Both Adam moments stay in host RAM. Store part of the FP32 EMA on the GPU.
ema_budget=768*1024**2
def init(k,p):
 global ema_budget
 nbytes=p.numel()*4
 on_gpu=nbytes<=ema_budget
 if on_gpu:ema_budget-=nbytes
 ema=p.detach().to(device='cuda' if on_gpu else 'cpu',copy=True).contiguous()
 return [torch.zeros(p.shape,dtype=torch.float32),torch.zeros(p.shape,dtype=torch.float32),ema]
S={k:init(k,p) for k,p in P.items()}
@torch.no_grad()
def update():
 norm=nn.utils.clip_grad_norm_(list(P.values()),1.,error_if_nonfinite=True,foreach=False).item()
 for k,p in P.items():
    assert p.grad is not None,k
    rate=base_lr*factor(step-1720)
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
        e[sl].lerp_(w.to(e.device),.02)
    p.grad=None
 return norm
def log(file,d):
 with (out/file).open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n')
@torch.no_grad()
def swap():
 for k,p in P.items():
    e=S[k][2]
    w=p.detach().to(device=e.device,copy=True)
    p.copy_(e);e.copy_(w)
@torch.no_grad()
def validate():
 model.mode(False)
 lo,hi=[torch.tensor(doc[k],device='cuda') for k in ('q01','q99')]
 y0=[];a0=[]
 rng=torch.Generator().manual_seed(24680)
 for j in range(0,len(val),4):
    keys,y=inputs(val[j:j+4])
    with torch.autocast('cuda',dtype=bf,cache_enabled=False):
        pred=model.infer(model.prepare(keys,None),torch.randn(len(keys),16,32,generator=rng).cuda()).float()
    a0.append(pred);y0.append(y)
 a=torch.cat(a0);y=torch.cat(y0)
 err=(2*(a-lo)/(hi-lo+1e-6)-1)-(2*(y-lo)/(hi-lo+1e-6)-1).clamp(-1,1)
 assert torch.isfinite(err).all()
 delta=(a-y)[:,0].abs()
 np.savez(out/f'pred_{step:04}.npz',prediction=a.cpu().numpy(),truth=y.cpu().numpy())
 return dict(step=step,pwm_L1=err[:,:,5:].abs().mean().item(),pwm_MSE=err[:,:,5:].square().mean().item(),chunk_L1=err.abs().mean().item(),chunk_MSE=err.square().mean().item(),first_L1=err[:,0].abs().mean().item(),first_MSE=err[:,0].square().mean().item(),joint_MAE=delta[:,:5].mean().item(),pwm_MAE=delta[:,5:].mean().item(),by_episode=err.abs().mean((1,2)).tolist())
def factor(t):
 warm=meta['warmup']
 return t/warm if t<=warm else .5*(1+math.cos(math.pi*(t-warm)/(860-warm)))
assert factor(43)==1. and factor(860)==0.
schedule=json.loads(Path('pi15_batches.json').read_text())
pace.tick=lambda:None
model.aug_images=None
begin=validate()
with np.load(out/'pred_1720.npz') as z,np.load(parent/f"pred_{meta['source_step']:04}.npz") as ref:
 np.testing.assert_array_equal(z['truth'],ref['truth'])
 np.testing.assert_allclose(z['prediction'],ref['prediction'],atol=1e-6,rtol=1e-5)
 begin.update(source_step=meta['source_step'],max_abs=float(abs(z['prediction']-ref['prediction']).max()))
assert abs(begin['pwm_L1']-meta['source_pwm_L1'])<1e-6
dump(out/'replay.json',begin)
print('verified warm start',begin['source_step'],begin['max_abs'])
pace.start()
start=time.time()
for epoch in range(10,meta['epochs']):
 order=train.copy();random.Random(42+epoch).shuffle(order)
 for offset in range(0,len(order),64):
    num=172*epoch+offset//64+1
    assert num==step+1
    step=num
    torch.manual_seed(420000+step)
    batch=order[offset:offset+64]
    assert [list(x) for x in batch]==schedule[step-1]
    model.mode(True)
    parts=[];losses=[];tic=time.time()
    images=transformed(step,batch) if sock else None
    for j in range(0,len(batch),4):
        keys,y=inputs(batch[j:j+4])
        model.expected_keys=[i+'_'+str(t) for i,t in batch[j:j+4]]
        model.aug_images=images[j:j+4] if images is not None else None
        with torch.autocast('cuda',dtype=bf,cache_enabled=False):
            ctx=model.prepare(keys,None)
            loss=model.loss(ctx,y,torch.randn(len(keys),16,32,device='cuda'),torch.rand(len(keys),device='cuda').pow(1/1.5))
        assert torch.isfinite(loss)
        (loss*(len(keys)/len(batch))).backward()
        parts.append(model.parts)
        losses.append(loss.item())
        del ctx,loss
        pace.tick()
        if step==1721:print('micro',j+len(keys),losses[-1],round(torch.cuda.max_memory_allocated()/2**20))
    model.aug_images=None
    del images
    if step==1721:
        gradients={k:p.grad.norm().item() for k,p in P.items() if p.grad is not None}
        dump(out/'gradients.json',gradients)
        for prefix in ('backbone.eagle_model.vision_model.','backbone.eagle_model.mlp1.','h.action_encoder.','h.action_decoder.','h.model.','h.target_model.'):
            assert any(k.startswith(prefix) and v>0 for k,v in gradients.items()),prefix
    gn=update()
    row=dict(step=step,epoch=epoch+1,loss=float(np.average(losses,weights=[len(batch[i:i+4]) for i in range(0,len(batch),4)])),grad_norm=gn,lr=base_lr*factor(step-1720),lr_factor=factor(step-1720),seconds=time.time()-tic,peak_MiB=torch.cuda.max_memory_allocated()/2**20,elapsed=time.time()-start)
    action,target=np.average(parts,axis=0,weights=[len(batch[i:i+4]) for i in range(0,len(batch),4)])
    row.update(action_mse=float(action),target_mse=float(target))
    print(row)
    log('train.jsonl',dict(row,windows=batch))
    if (step-1720)%50==0 or step%172==0:
        swap()
        h=validate()
        swap()
        score=h['pwm_L1']
        print('val',step,score)
        if score<best:
            best=score
            save(weightdir/'best.pt',dict(meta=meta,step=step,weights={k:s[2] for k,s in S.items()},cap_buffers={k:b.cpu() for k,b in model.named_buffers() if k.startswith('h.target_model.')}))
            dump(out/'best.json',h)
        if step==meta['total_steps']:
            save(weightdir/'last.pt',dict(meta=meta,step=step,weights={k:s[2] for k,s in S.items()},cap_buffers={k:b.cpu() for k,b in model.named_buffers() if k.startswith('h.target_model.')}))
            dump(out/'last.json',h)
        log('val.jsonl',h)
        import subprocess
        subprocess.run([sys.executable,str(out/'plot.py')],check=True)
if sock:sock.close()
assert step==meta['total_steps']==2580
dump(out/'done.json',dict(step=step,best=best))
