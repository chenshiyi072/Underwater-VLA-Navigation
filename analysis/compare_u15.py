import numpy as np,csv,json,math,itertools,hashlib
from pathlib import Path as P
read=lambda f:json.loads(P(f).read_bytes())
lines=lambda f:[json.loads(x) for x in f.read_bytes().splitlines()]
def rows(f):
 with open(f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(f,v):
 with open(P('results600')/f,'w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
ids={r['source_id']:r['group'] for r in rows('group_names.csv')}
p=P('u15eval')
ids.update({'nav-u0-07':'U0_nativeAugPh_CAP_epoch15_resume','nav-u0-08':'U0_originPh_CAP_epoch15_resume'})
P('results600').mkdir(exist_ok=True)
save('group_names.csv',[dict(source_id=k,group=v) for k,v in ids.items()])
assert (p/'protocol.json').read_bytes()==P('nav40/protocol.json').read_bytes()
names=['nav-u0-07','nav-u0-08']
training=rows('results/training.csv')
for i,g in enumerate(names):
 d=P('data')/g
 tr=lines(d/'train.jsonl');va=lines(d/'val.jsonl')
 cfg=read(d/'config.json');b=read(d/'best.json');v=read(d/'verify15.json');r=read(d/'replay.json')
 assert all(abs(t['loss']-t['action_mse']-t['target_mse'])<1e-5 for t in tr)
 assert cfg['target_weight']==1 and cfg['tune_llm']==False and cfg['trainable']==1201508455
 parent=cfg['source_group']
 assert cfg['source_sha256']==read('nav40/training_verified.json')['groups'][parent]['sha256']
 assert r['source_step']==cfg['source_step']==[688,1450][i] and r['max_abs']<1e-6
 assert cfg['optimizer_reset'] and cfg['augmentation']==bool(1-i) and cfg['epochs']==15
 assert len(tr)==860 and [x['step'] for x in tr]==list(range(1721,2581))
 assert [x['windows'] for x in tr]==read(d/'scripts'/'pi15_batches.json')[1720:]
 assert [x['step'] for x in va]==[1720+x for x in sorted(set(range(50,861,50))|set(range(172,861,172)))]
 assert b==min(va,key=lambda t:t['pwm_L1'])
 assert v['weights']['best']['sha256']==read(p/'training_verified.json')['groups'][g]['sha256']
 assert b['step']==v['weights']['best']['step']
 np.testing.assert_array_equal(np.load(d/'pred_1720.npz')['prediction'],np.load(d.parent/parent/('pred_%04d.npz'%cfg['source_step']))['prediction'])
 lo,hi=[np.asarray(cfg['statistics'][k],np.float32) for k in ['q01','q99']]
 norm=lambda a:2*(a-lo)/(hi-lo+1e-6)-1
 for x in [r]+va:
  with np.load(d/('pred_%04d.npz'%x['step'])) as z:
   e=norm(z['prediction'])-norm(z['truth']).clip(-1,1)
   assert e.shape==(20,16,13)
   np.testing.assert_allclose([abs(e[:,:,5:]).mean(),(e[:,:,5:]**2).mean(),abs(e).mean()],[x['pwm_L1'],x['pwm_MSE'],x['chunk_L1']],atol=1e-6)
 training.append(dict(id=ids[g],steps=len(tr),checks=len(va),step_hours=round(sum(x['seconds'] for x in tr)/3600,3),last_step=2580,final_dev=va[-1]['pwm_L1']))
 print(g,'epoch losses',[round(np.mean([t['loss'] for t in tr[j:j+172]]),5) for j in range(0,860,172)])
save('training.csv',training)
for file in ['cases.csv','summary.csv']:
 old=rows(P('results')/file);new=rows(p/'analysis'/file)
 for x in new:x['group']=ids[x['group']]
 save(file,old+new)
 if file=='cases.csv':cases=old+new
assert len(cases)==600
groups=list(ids.values());assert len(groups)==15
vec={};ref=None
for g in groups:
 part=sorted([x for x in cases if x['group']==g],key=lambda x:int(x['episode']))
 sig=[(x['episode'],x['seed'],x['scene_sha']) for x in part]
 if not ref:ref=sig
 assert len(part)==40 and sig==ref
 vec[g]=np.array([int(x['success']) for x in part])
pairs=rows('results/pairs.csv')
rng=np.random.default_rng(42)
for a,b in itertools.combinations(groups,2):
 if b not in groups[-2:]:continue
 diff=vec[b]-vec[a];gain=int(sum(diff>0));loss=int(sum(diff<0));n=gain+loss
 lo,hi=np.quantile(rng.choice(diff,(20000,40)).mean(1),[.025,.975])
 pairs.append(dict(first=a,second=b,both=int(sum(vec[b]*vec[a])),gain=gain,loss=loss,neither=int(sum((vec[a]+vec[b])==0)),delta=diff.mean(),low=lo,high=hi,delta39=np.delete(diff,19).mean(),mcnemar=min(1,2*sum(math.comb(n,j) for j in range(min(gain,loss)+1))/2**n)))
 if a.startswith(('U0_originPh_CAP_epoch10','U0_nativeAugPh','U0_author')):print(a,b,gain,loss,lo,hi,'gain',np.where(diff>0)[0]+1,'loss',np.where(diff<0)[0]+1)
assert len(pairs)==105
save('pairs.csv',pairs)