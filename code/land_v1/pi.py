"""Torch execution of the local pi05_u0bot Gemma/SigLIP Orbax parameters.
Prefix uses full self-attention. Masked right wrist and language padding are removed;
for the remaining tokens the openpi cumsum positions and valid keys are unchanged.
"""
from common import *
root=Path('pi_weights')
def read(key,i=None,dt=bf):
    a=np.load(root/(key+'.npy'),mmap_mode='c')
    a=torch.from_numpy(a if i is None else a[i])
    if a.dtype==torch.uint16:a=a.view(bf)
    return a.to(device='cuda',dtype=dt)
def par(x):return nn.Parameter(x.contiguous(),requires_grad=False)
def dense(key,i=None,dt=bf):
    w=read(key+'.kernel',i,dt)
    b=read(key+'.bias',i,dt)
    with torch.device('meta'):m=nn.Linear(w.size(0),w.size(1))
    m.weight=par(w.T)
    m.bias=par(b)
    return m
def rope(x,theta):
    cos,sin=theta
    a,b=x.float().chunk(2,-1)
    return torch.cat((a*cos-b*sin,b*cos+a*sin),-1).to(bf)
def phases(start,n):
    pos=torch.arange(start,start+n,device='cuda').float()
    angle=pos[:,None]/(10000**(torch.arange(128,device='cuda').float()/128))[None,:]
    return angle.cos(),angle.sin()
def norm(x):
    x=x.float()
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
def adaptive(x,linear,cond):
    scale,shift,gate=linear(cond)[:,None].chunk(3,-1)
    return (norm(x)*(1+scale.float())+shift.float()).to(bf),gate
def attend(q,k,v):
    b,h,s,d=q.shape
    y=F.scaled_dot_product_attention(q,k.expand(-1,h,-1,-1),v.expand(-1,h,-1,-1))
    return y.transpose(1,2).reshape(b,s,h*d)
class Block(nn.Module):
    def __init__(self,i,expert=False,lora=False):
        super().__init__()
        suf='_1' if expert else ''
        d=1024 if expert else 2048
        self.expert=expert
        self.last=(i==17 and not expert)
        self.lora=lora
        def r(name):return read('llm.layers.'+name,i)
        k,v=r('attn.kv_einsum'+suf+'.w').unbind(0)
        self.k=par(k[0].T)
        self.v=par(v[0].T)
        if expert:
            self.norm1=dense('llm.layers.pre_attention_norm_1.Dense_0',i)
            self.norm2=dense('llm.layers.pre_ffw_norm_1.Dense_0',i)
        else:
            self.norm1=par(r('pre_attention_norm.scale').float())
            if self.last:return
            self.norm2=par(r('pre_ffw_norm.scale').float())
        self.q=par(r('attn.q_einsum'+suf+'.w').transpose(1,2).reshape(2048,d))
        self.out=par(r('attn.attn_vec_einsum'+suf+'.w').reshape(2048,d).T)
        self.gate=par(r('mlp'+suf+'.gating_einsum').transpose(1,2).reshape(-1,d))
        self.proj=par(r('mlp'+suf+'.linear').T)
        if lora:
            for name,width in [('qa',2048),('va',256)]:
                m=nn.Module()
                m.A=nn.Parameter(torch.empty(16,d,device='cuda'))
                nn.init.kaiming_uniform_(m.A,a=math.sqrt(5))
                m.B=nn.Parameter(torch.zeros(width,16,device='cuda'))
                setattr(self,name,m)
    def forward(self,x,theta,prefix=None,cond=None):
        if self.expert:z,a=adaptive(x,self.norm1,cond)
        else:z=(norm(x)*(1+self.norm1)).to(bf)
        k=rope(F.linear(z,self.k)[:,None],theta)
        v=F.linear(z,self.v)[:,None]
        if self.last:return None,k,v
        q=F.linear(z,self.q)
        if self.lora:
            q=q+2*F.linear(F.linear(z,self.qa.A),self.qa.B)
            v=v+2*F.linear(F.linear(z,self.va.A),self.va.B)[:,None]
        q=rope(q.view(len(x),x.size(1),8,256).transpose(1,2),theta)
        if self.expert:
            k=torch.cat([prefix[0],k],2)
            v=torch.cat([prefix[1],v],2)
        y=F.linear(attend(q,k,v),self.out)
        x=x+(a*y if self.expert else y)
        if self.expert:z,a=adaptive(x,self.norm2,cond)
        else:z=(norm(x)*(1+self.norm2)).to(bf)
        gate,value=F.linear(z,self.gate).chunk(2,-1)
        y=F.linear(F.gelu(gate,approximate='tanh')*value,self.proj)
        x=x+(a*y if self.expert else y)
        pace.tick()
        return x if self.expert else (x,k,v)

class Policy(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.total=sum(math.prod(v['shape']) for v in json.loads((root/'summary.json').read_text()).values())
        self.prefix=nn.ModuleDict()
        self.expert=nn.ModuleList(Block(i,True,variant=='lora') for i in range(18))
        self.action_in=dense('action_in_proj')
        self.action_out=dense('action_out_proj')
        self.time_in=dense('time_mlp_in')
        self.time_out=dense('time_mlp_out')
        self.final=dense('llm.final_norm_1.Dense_0')
        self.denoising=10
        if variant=='large':
            self.prefix=nn.ModuleDict({str(i):Block(i) for i in range(12,18)})
            self.requires_grad_(True)
        elif variant=='small':
            for b in self.expert[-14:]:b.requires_grad_(True)
        if variant!='lora':
            self.final.requires_grad_(True)
            self.action_in.requires_grad_(True)
            self.time_in.requires_grad_(True)
            self.time_out.requires_grad_(True)
        self.action_out.requires_grad_(True)
        for p in self.parameters():
            if p.requires_grad:p.data=p.data.float()
        stats=land.statistics()
        self.lo,self.hi=[torch.tensor(stats[k][:13],device='cuda') for k in ['q01','q99']]
        self.frq=2*math.pi/(.004*1000**torch.linspace(0,1,512,device='cuda'))
    def mode(self,training):
        self.train(training)
    def prepare(self,keys,states):
        records=[load(Path('pi')/(k+'.pt')) for k in keys]
        n=12 if self.prefix else 18
        cache=torch.stack([r[0][:n] for r in records],2).cuda()
        bank=list(cache.unbind(0))
        length=cache.size(-2)
        if self.prefix:
            x=torch.stack([r[1] for r in records]).cuda()
            theta=phases(0,length)
            for b in self.prefix.values():
                if self.training:x,k,v=checkpoint(b,x,theta,use_reentrant=False)
                else:x,k,v=b(x,theta)
                bank.append((k,v))
        return bank,phases(length,16)
    def velocity(self,ctx,z,t):
        bank,theta=ctx
        phase=t[:,None]*self.frq
        cond=F.silu(self.time_out(F.silu(self.time_in(torch.cat([phase.sin(),phase.cos()],1)))))
        x=self.action_in(z)
        for b,kv in zip(self.expert,bank):
            x=b(x,theta,kv,cond)
        return self.action_out(adaptive(x,self.final,cond)[0]).float()
    def loss(self,ctx,y,noise,t):
        y=F.pad(2*(y-self.lo)/(self.hi-self.lo+1e-6)-1,(0,19))
        t=t*.999+.001
        z=y+t[:,None,None]*(noise-y)
        return F.mse_loss(self.velocity(ctx,z,t),noise-y)
    def infer(self,ctx,noise):
        a=noise
        for i in range(self.denoising):
            t=a.new_full((len(a),),1-i/self.denoising)
            a=a-self.velocity(ctx,a,t)/self.denoising
        return (a[:,:,:13]+1)*.5*(self.hi-self.lo+1e-6)+self.lo
