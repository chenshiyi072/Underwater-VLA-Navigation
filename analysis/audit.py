import json,sys,hashlib,csv,math,itertools,re
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])
out=Path(sys.argv[2])
live=base/'live'
read=lambda p:json.loads(p.read_bytes())
lines=lambda p:[json.loads(x) for x in p.read_bytes().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
 with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
protocol=read(base/'protocol.json')
gate=read(base/'training_verified.json')
assert gate['verified'] and gate['protocol_sha256']==sha(base/'protocol.json')
groups=gate['groups']
assert len(groups)==10 and not list(live.glob('*/*/missing.json'))
assert read(live/'complete.json')==read(base/'complete.json')==read(live/'progress.json')
assert len(list(live.glob('*/*/accepted.json')))==400
out.mkdir(parents=True,exist_ok=True)
stats=[];cases=[];pairs=[];vectors={};hashes={}
for g,item in groups.items():
 root=live/g
 assert read(root/'load.json')['checkpoint']==item
 replay=re.findall('dev sanity max delta ([0-9.eE+-]+)',(root/'server.log').read_text(errors='replace'))
 assert len(replay)>=2 and all(float(x)==0 for x in replay),(g,replay)
 rows=[];lat=[];ms=[]
 for ep in range(1,41):
  folder=root/str(ep)
  r=read(folder/'accepted.json')
  d=folder/str(r['attempt'])
  assert r['episode']==ep and r['group']==g and r['fault'] is None
  assert all(r[k]==v for k,v in read(d/'result.json').items())
  for file,h in protocol['scenes'][str(ep)].items():assert sha(d/file)==h==sha(base/'scenes'/str(ep)/file)
  assert r['sha256']==sha(d/'lake.scn')
  init=read(d/'init.json')
  assert init['scene_seed']==(2026122941 if ep==19 else 2026122900+ep) and init['noise_seed']==42+ep
  goal=np.load(d/'path.npy')[-1]
  assert np.allclose(goal[:3],[0,-6,.3]) and np.allclose(goal,init['path'][-1])
  t=lines(d/'trace.jsonl')
  assert t[0]['xyz']==r['initial'][2] and math.dist(t[0]['xyz'],init['position'])<.2
  assert 2<=len(t)<=361 and (r['success'] or len(t)==361)
  for i,z in enumerate(t[1:],1):
   dist=math.dist(z['xyz'],goal[:3])
   angle=abs(math.remainder(z['yaw']-goal[3],2*math.pi))
   assert abs(z['distance']-dist)<1e-6 and z['scheduled']==i/2 and z['wall']>t[i-1]['wall']
   assert z['success']==(dist<=1 and angle<=3.14 and z['observed']<=180)
   assert not z['success'] or i==len(t)-1
  assert all(r[k]==v for k,v in t[-1].items())
  c=lines(d/'commands.jsonl');q=lines(d/'requests.jsonl');l=lines(d/'latencies.jsonl')
  assert len(c)==r['commands'] and len(q)==len(l)==r['requests']
  assert all((x['window'],x['offset'])==(j//16+1,j%16) for j,x in enumerate(c))
  assert all(a['index']==b['index']==i+1 for i,(a,b) in enumerate(zip(q,l)))
  v=np.array([x['actions'] for x in q],dtype=np.float32)
  assert v.shape==(len(q),16,13)
  a=v.reshape(-1,13)[:len(c),5:]
  hist=np.pad(a,((4,0),(0,0)))
  expected=np.clip(.8*a+.2*np.stack([hist[j:j+len(c)] for j in range(5)]).mean(0),-1,1)
  np.testing.assert_allclose(expected,[x['pwm'] for x in c],atol=1e-6)
  times=np.array([x['pub'] for x in c])
  assert np.all(np.diff(times)>0)
  lat.extend(x['duration']*1000 for x in l);ms.extend(x['model_ms'] for x in q)
  rows.append(dict(group=g,episode=ep,seed=init['scene_seed'],attempt=r['attempt'],success=int(r['success']),wall=r['wall'],sim=r['sim'],start=r['initial_distance'],end=r['distance'],best=r['best'],commands=len(c),requests=len(q),hz=r['hz'],command_span=times[-1]-times[0],scene_sha=r['sha256']))
  for f in [folder/'accepted.json']+[d/name for name in ['result.json','trace.jsonl','commands.jsonl','requests.jsonl','latencies.jsonl','init.json','path.npy','lake.scn']]:
   hashes[f.relative_to(base).as_posix()]=sha(f)
 cases.extend(rows)
 y=vectors[g]=np.array([x['success'] for x in rows])
 assert read(live/'complete.json')[g]==dict(completed=40,success=int(y.sum()),missing=[])
 p=y.mean();h=1.959964;n=len(y);k=h*h/n
 lo,hi=(p+k/2+np.array([-1,1])*h*math.sqrt((p*(1-p)+k/4)/n))/(1+k)
 stats.append(dict(group=g,step=item['best_step'],dev=item['pwm_L1'],wins=int(y.sum()),rate=p,low=lo,high=hi,wins39=int(y.sum()-y[19]),rate39=(y.sum()-y[19])/39,cmd_hz=sum(x['commands']-1 for x in rows)/sum(x['command_span'] for x in rows),req_hz=sum(x['requests'] for x in rows)/sum(x['wall'] for x in rows),model_ms=np.median(ms),bridge_ms=np.median(lat),median_success_s=np.median([x['wall'] for x in rows if x['success']])))
 print(g,y.sum(),flush=True)
rng=np.random.default_rng(42)
for a,b in itertools.combinations(groups,2):
 diff=vectors[b]-vectors[a];gain=int(sum(diff>0));loss=int(sum(diff<0));n=gain+loss
 lo,hi=np.quantile(rng.choice(diff,(20000,40)).mean(1),[.025,.975])
 pairs.append(dict(first=a,second=b,both=int(sum(vectors[b]*vectors[a])),gain=gain,loss=loss,neither=int(sum((vectors[a]+vectors[b])==0)),delta=diff.mean(),low=lo,high=hi,delta39=np.delete(diff,19).mean(),mcnemar=min(1,2*sum(math.comb(n,j) for j in range(min(gain,loss)+1))/2**n)))
save('cases.csv',cases);save('summary.csv',stats);save('pairs.csv',pairs)
(out/'evidence.json').write_text(json.dumps(hashes,indent=2))
