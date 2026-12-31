from pathlib import Path
import numpy as np,sys,hashlib,json
sys.path.insert(0,'../oft6_v1')
from prepare import arrays,base
q=Path('nav_four_20261227')
doc=json.loads(Path('NAV-01/split.json').read_text())
records=[];features=[]
for split in ('train','val','test'):
 for i in doc[split]:
    folder='test' if split=='test' else 'train'
    a,s=arrays(folder,i)
    trail=np.c_[a,s].astype('<f4')
    h=lambda x:hashlib.sha256(x).hexdigest()
    files=[base/folder/f'videos/chunk-{i//1000:03}/observation.images.{view}/episode_{i:06}.mp4' for view in ['ego','wrist']]
    records.append(dict(split=split,episode=i,frames=len(a),state_action=h(trail.tobytes()),action=h(a.tobytes()),video=h(b''.join(path.read_bytes() for path in files))))
    features.append(trail[np.linspace(0,len(a)-1,32).astype(int)])
    if folder=='test':
        for group in ['NAV-01','nav-pi0.5-2','nav-u0-01','nav-u0-02']:
            with np.load(q/'causal'/group/f'ep{i:02}.npz') as z:assert np.array_equal(z['actions'],a)
x=np.array(features,dtype=np.float64)
x=(x/np.maximum(x.std((0,1)),.001)).reshape(len(x),-1)
out={}
for l,r in [('train','val'),('train','test'),('val','test')]:
 u=[i for i,d in enumerate(records) if d['split']==l]
 v=[i for i,d in enumerate(records) if d['split']==r]
 dist=np.sqrt(np.mean((x[u,None,:]-x[None,v,:])**2,axis=-1))
 match={k:len(set(records[i][k] for i in u)&set(records[i][k] for i in v)) for k in ['state_action','video','action']}
 match.update(min_rms=float(dist.min()),close=int((dist<.02).sum()),pairs=dist.size)
 out[l+'_'+r]=match
print(out)
(q/'data_audit.json').write_text(json.dumps(dict(cross_split=out,records=records),indent=2))
