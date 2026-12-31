"""Single-embodiment U0 navigation. All shared modules start at NVIDIA GR00T base."""
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import land_config as land
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import GR00TTransform,collate
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.action_head.flow_matching_action_head import CategorySpecificLinear,Conv1DAttentionProcessor
from audit import load_data

def checkpoint_layers(blocks):
    def wrap(fn):
        def f(*args,**kwargs):
            if not torch.is_grad_enabled():return fn(*args,**kwargs)
            return checkpoint(fn,*args,use_reentrant=False,**kwargs)
        return f
    for block in blocks:
        block.forward=wrap(block.forward)

class FixedTokens(nn.Module):
    """Only the prompt and two fixed-size image placeholders occur in NAV."""
    def __init__(self,embedding,ids):
        super().__init__()
        self.register_buffer('ids',ids.clone(),persistent=False)
        self.register_buffer('value',embedding(ids).detach().clone(),persistent=False)
    def forward(self,ids):
        assert torch.equal(ids,self.ids.expand(len(ids),-1))
        return self.value.expand(len(ids),-1,-1).clone()

def init_target(module):
    if isinstance(module,(nn.Linear,nn.Conv1d)):
        nn.init.kaiming_normal_(module.weight,mode='fan_out',nonlinearity='relu')
        if module.bias is not None:nn.init.zeros_(module.bias)
    elif isinstance(module,nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

class U0Nav(nn.Module):
    def encode(self,views):
        inputs=[self.tr._apply_vlm_processing(dict(images=pair[:,None].transpose(0,1,4,2,3),language=self.task)) for pair in views]
        return collate(inputs,self.tr.eagle_processor)
    def __init__(self,doc,raw,cfg):
        super().__init__()
        self.use_aug=cfg["augmentation"]
        self.task,self.raw=doc['task'],raw
        self.states,self.targets,statistics=load_data()
        assert statistics==cfg['target_statistics']
        self.tr=GR00TTransform(state_horizon=1,action_horizon=16,target_pos_horizon=1,max_state_dim=64,max_action_dim=32,max_target_pos_dim=6)
        self.tr.embodiment_tag=EmbodimentTag.NEW_EMBODIMENT
        self.tr.eval()
        assert self.tr.get_embodiment_tag()==31
        base=land.require_model('u0')
        assert base.name=='GR00T-N1.5-3B'
        obj=GR00T_N1_5.from_pretrained(str(base),torch_dtype=torch.bfloat16,local_files_only=True,low_cpu_mem_usage=True,
            tune_visual=True,tune_llm=False,tune_projector=True,tune_diffusion_model=True)
        self.backbone,self.h=obj.backbone,obj.action_head
        del obj
        eagle=self.backbone.eagle_model
        llm=eagle.language_model
        assert not any(p.requires_grad for p in llm.parameters())
        # Drop unused text logits and replace the frozen table by exactly this task's embeddings.
        ids=self.encode([raw(f"{doc['train'][0]}_0")])['eagle_input_ids']
        fixed=FixedTokens(llm.get_input_embeddings(),ids)
        llm.set_input_embeddings(fixed)
        llm.lm_head=nn.Identity()
        llm.config.use_cache=False
        # The auxiliary head is new in U0 and absent from NVIDIA's safetensors.
        self.h.target_model=Conv1DAttentionProcessor(2048,6).apply(init_target)
        self.h.config.target_loss_weight=1.
        assert sum(p.numel() for p in self.h.target_model.parameters())==cfg['cap_parameters']
        # Compact the lookup table, preserving the exact parameters of embodiment 31 at index 0.
        count=0
        for m in self.h.modules():
            if isinstance(m,CategorySpecificLinear):
                assert m.num_categories==32
                for key in ('W','b'):
                    setattr(m,key,nn.Parameter(getattr(m,key).detach()[31:32].clone()))
                m.num_categories=1
                count+=1
        assert count==7 and self.h.action_horizon==16 and self.h.num_inference_timesteps==4
        self.h.set_trainable_parameters(True,True)
        checkpoint_layers(llm.model.layers)
        checkpoint_layers(eagle.vision_model.vision_model.encoder.layers)
        checkpoint_layers(self.h.model.transformer_blocks)
        checkpoint_layers(self.h.vl_self_attention.transformer_blocks)
        for p in self.parameters():
            p.data=p.data.to(device='cuda',dtype=torch.float32 if p.requires_grad else torch.bfloat16)
        self.cuda()
        self.lo,self.hi=[torch.tensor(cfg['statistics'][k],device='cuda') for k in ('min','max')]
        torch.cuda.empty_cache()
    def mode(self,training):
        self.train(training)
        self.backbone.eagle_model.language_model.eval()
    def prepare(self,keys,_):
        if self.training and self.use_aug:
            assert keys==self.expected_keys
            imgs=np.clip(np.rint((self.aug_images+1)*127.5),0,255).astype('uint8')
        else:
            imgs=[self.raw(k) for k in keys]
        batch=self.encode(imgs)
        data={k:(v.to('cuda',torch.bfloat16) if torch.is_floating_point(v) else v.cuda()) for k,v in batch.items()}
        result=self.backbone(self.backbone.prepare_input(data))
        mask=result.backbone_attention_mask
        assert mask.bool().all()
        h=self.h
        x=h.vl_self_attention(h.vlln(result.backbone_features))
        ids=torch.zeros(len(keys),device='cuda',dtype=torch.long)
        st=torch.tensor(np.stack([self.states[i][int(t)] for i,t in (k.split('_') for k in keys)]),device='cuda')
        state=torch.cat([z for v in st.split([5,8,5,3,3,3,1,1],-1) for z in (v.sin(),v.cos())],-1)
        state=h.state_encoder(F.pad(state[:,None],(0,6)),ids)
        sa=torch.cat([state,h.future_tokens.weight[None].expand(len(keys),-1,-1)],1)
        return x,ids,sa,mask
    def velocity(self,ctx,a,t):
        x,ids,sa,mask=ctx
        h=self.h
        step=(t*h.num_timestep_buckets).long()
        tokens=h.action_encoder(a,step,ids)+h.position_embedding.weight[None,:16]
        y=h.model(hidden_states=torch.cat([sa,tokens],1),encoder_hidden_states=x,timestep=step,
                  encoder_attention_mask=mask if self.training else None)
        return h.action_decoder(y[:,-16:],ids).float()
    def loss(self,ctx,raw_y,noise,t):
        span=self.hi-self.lo
        normalized=2*(raw_y-self.lo)/span.masked_fill(span==0,1)-1
        y=F.pad(normalized.masked_fill(span==0,0),(0,19))
        t=(.999-t)/.999
        z=noise+(y-noise)*t[:,None,None]
        action=F.mse_loss(self.velocity(ctx,z,t)[:,:,:13],(y-noise)[:,:,:13])
        # CAP labels are fetched only after action prediction, never included in context.
        label=torch.tensor(np.stack([self.targets[i][int(t)] for i,t in (k.split('_') for k in self.expected_keys)]),device='cuda')
        target=F.mse_loss(self.h.target_model(ctx[0],ctx[3]).float(),label)
        self.parts=torch.stack([action.detach(),target.detach()]).cpu().tolist()
        return action+target
    def infer(self,ctx,noise):
        a=noise
        for i in range(4):
            t=a.new_full((len(a),),i/4.)
            a=a+self.velocity(ctx,a,t)/4.
        return (a[:,:,:13]+1)*.5*(self.hi-self.lo)+self.lo
    def restore(self,path):
        obj=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        assert obj['meta']['id31_only'] and obj['meta']['group'] in ('nav-u0-03','nav-u0-08')
        expected={k for k,p in self.named_parameters() if p.requires_grad}
        assert expected==set(obj['weights'])
        self.load_state_dict({**obj['weights'],**obj['cap_buffers']},strict=False)
        self.mode(False)
        return obj['step']

