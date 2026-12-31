from pi import *
from functools import partial
import sentencepiece
def layer(x,w):
    def normed(v,k):
        n='LayerNorm_'+str(k)
        return F.layer_norm(v.float(),(1152,),w[n+'.scale'],w[n+'.bias'],1e-6).to(bf)
    def linear(v,k):
        return F.linear(v,w[k+'.kernel'].reshape(v.size(-1),-1).T,w[k+'.bias'].flatten())
    z=normed(x,0)
    att='MultiHeadDotProductAttention_0.'
    q,k,v=[linear(z,att+key).view(len(x),256,16,72).transpose(1,2) for key in ['query','key','value']]
    a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(len(x),256,1152)
    x=x+linear(a,att+'out')
    x=x+linear(F.gelu(linear(normed(x,1),'MlpBlock_0.Dense_0'),approximate='tanh'),'MlpBlock_0.Dense_1')
    pace.tick()
    return x

class AuthorPolicy(Policy):
    def __init__(self,variant):
        assert variant=='author_freeze'
        super().__init__('small')
        self.requires_grad_(True)
        for p in self.parameters():p.data=p.data.float()
        self.blocks=nn.ModuleList(Block(i) for i in range(18))
        assert not any(p.requires_grad for p in self.blocks.parameters())
        self.tok=sentencepiece.SentencePieceProcessor(model_file='paligemma_tokenizer.model')
        self.table=np.load(root/'llm.embedder.input_embedding.npy',mmap_mode='r')
        self.tokens={}
        self.w={}
        self.layers=[{} for _ in range(27)]
        for file in sorted(root.glob('img.*.npy')):
            k=file.stem[4:]
            v=read(file.stem,dt=torch.float32)
            if k.startswith('Transformer.encoderblock.'):
                for i in range(27):
                    p=nn.Parameter(v[i])
                    self.register_parameter('img_'+str(i)+'_'+k.replace('.','_'),p)
                    self.layers[i][k.split('.',2)[2]]=p
            else:
                p=nn.Parameter(v)
                self.register_parameter('img_'+k.replace('.','_'),p)
                self.w[k]=p
        torch.cuda.empty_cache()
    def prepare(self,keys,states):
        task=wins[keys[0].split('_')[0]]['task']
        assert all(wins[k.split('_')[0]]['task']==task for k in keys)
        if task not in self.tokens:
            ids=self.tok.encode(task.strip().replace('_',' ').replace('\n',' '),add_bos=True)+self.tok.encode('\n')
            emb=torch.tensor(self.table[ids],device='cuda')
            self.tokens[task]=(emb.view(bf) if emb.dtype==torch.uint16 else emb.to(bf))*math.sqrt(2048)
        tokens=self.tokens[task]
        w=self.w
        if self.training:
            assert self.expected_keys==keys
            photos=torch.from_numpy(self.aug_images).cuda().reshape(-1,224,224,3)
        else:
            photos=torch.tensor(np.stack([im for k in keys for im in raw(k)[:2]]),device='cuda')
        with torch.autocast('cuda',enabled=False):
            x=F.conv2d((photos.permute(0,3,1,2) if self.training else photos.float().permute(0,3,1,2)/127.5-1),w['embedding.kernel'].permute(3,2,0,1),w['embedding.bias'],stride=14).flatten(2).transpose(1,2)
            x=(x+w['pos_embedding']).to(bf)
        for g in self.layers:
            x=checkpoint(partial(layer,w=g),x,use_reentrant=False) if self.training else layer(x,g)
        z=F.layer_norm(x.float(),(1152,),w['Transformer.encoder_norm.scale'],w['Transformer.encoder_norm.bias'],1e-6)
        imgs=F.linear(z.to(bf),w['head.kernel'].T,w['head.bias']).view(len(keys),512,2048)
        x=torch.cat([imgs,tokens[None].expand(len(keys),-1,-1)],1)
        phase=phases(0,x.size(1));bank=[]
        for b in self.blocks:
            x,k,v=checkpoint(b,x,phase,use_reentrant=False) if self.training else b(x,phase)
            bank.append((k,v))
        return bank,phases(512+len(tokens),16)

