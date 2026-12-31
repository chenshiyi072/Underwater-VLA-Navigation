import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nav_paths as resources
import av,csv,hashlib,json,random,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

base=resources.USIM
seed=20261222
def episode(split,i):
    return base/split/f'data/chunk-{i//1000:03}/episode_{i:06}.parquet'

def arrays(split,i):
    table=pq.read_table(episode(split,i),columns=['action','observation.state'],use_threads=False)
    return [np.array(col.combine_chunks().values).reshape(len(table),-1) for col in table.columns]

def strata(split):
    rows=[json.loads(l) for l in (base/split/'meta/episodes.jsonl').read_text().splitlines()]
    with (base/split/f'episode_frame_summary_lerobot_{split}.csv').open() as f:
        counts={(int(r['Episode_Count']),int(r['Total_Frames'])):r['Subfolder'] for r in csv.DictReader(f) if r['Subfolder']!='Total'}
    assert len(counts)==20
    n=0
    while n<len(rows):
        hits=[(c,name) for (c,t),name in counts.items() if sum(r['length'] for r in rows[n:n+c])==t]
        assert len(hits)==1,hits
        size,name=hits[0]
        for row in rows[n:n+size]:
            assert row['episode_index']==n
            row['scene']=name
            n+=1
    return rows

def audit():
    train,test=strata('train'),strata('test')
    assert len(train)==1750 and len(test)==525
    digests,desc=[],[]
    for split,rows in [('train',train),('test',test)]:
        for r in rows:
            a,s=arrays(split,r['episode_index'])
            assert len(a)==r['length'] and np.isfinite(a).all() and np.isfinite(s).all()
            digests.append(hashlib.sha256(a.tobytes()+s.tobytes()).hexdigest())
            desc.append(np.concatenate([a,s],axis=1)[np.linspace(0,len(a)-1,32).astype(int)])
    f=np.array(desc,dtype=np.float64)
    f=(f/np.maximum(f.std(axis=(0,1)),0.001)).reshape(len(f),-1)
    z=np.sum(f*f,axis=1)
    dist=z[:,None]+z[None,:]-2*(f@f.T)
    ii,jj=np.where(np.triu(dist<0.02**2*f.shape[1],1))
    excluded=set()
    pairs=[]
    for i,j in zip(ii.tolist(),jj.tolist()):
        if i>=1750:continue
        excluded.add(i if j>=1750 else j)
        pairs.append([i,j if j<1750 else 'test_'+str(j-1750),digests[i]==digests[j]])
    Path('audit.json').write_text(json.dumps(dict(pairs=pairs,excluded=sorted(excluded),hashes=digests),indent=2))
    print('audit',len(pairs),len(excluded),flush=True)
    rng=random.Random(seed)
    selected=dict(small=[],large=[],val=[],pool=[])
    scenes=sorted({r['scene'] for r in train})
    for scene in scenes:
        all_ids=[r['episode_index'] for r in train if r['scene']==scene]
        ids=[i for i in all_ids if i not in excluded]
        rng.shuffle(ids)
        if 0 in ids: # already seen in the memory probe
            ids.remove(0)
            ids.insert(0,0)
        unit=len(all_ids)//25
        assert len(ids)>=13*unit
        selected['small']+=ids[:2*unit]
        selected['large']+=ids[:8*unit]
        selected['val']+=ids[-5*unit:]
        selected['pool']+=ids[:-5*unit]
    assert set(selected['small'])<=set(selected['large'])<=set(selected['pool'])
    assert not set(selected['val']) & set(selected['pool'])
    windows={}
    for i in sorted(selected['large']+selected['val']):
        m=train[i]['length']-15
        k=8 if i in selected['small'] else 2 if i in selected['large'] else 1
        edges=np.linspace(0,m,k+1).astype(int)
        times=[rng.randrange(a,b) for a,b in zip(edges,edges[1:])]
        if k==8: # one per half for the nested larger split
            order=[rng.randrange(4),rng.randrange(4,8)]
            times=[times[j] for j in order+[h for h in range(8) if h not in order]]
        windows[str(i)]={'scene':train[i]['scene'],'task':train[i]['tasks'][0],'times':times}
    selected.update(windows=windows,seed=seed)
    Path('split.json').write_text(json.dumps(selected,indent=2))
    print('split',[(k,len(selected[k])) for k in ['small','large','val','pool']],len(windows),flush=True)

def extract(item):
    key,r=item
    i=int(key)
    out=Path('frames')/(key+'.npz')
    if out.exists():return
    a,_=arrays('train',i)
    times=r['times']
    d={'action':np.stack([a[t:t+16] for t in times])}
    for view in ['ego','wrist']:
        movie=base/'train'/f'videos/chunk-{i//1000:03}/observation.images.{view}/episode_{i:06}.mp4'
        frames={}
        with av.open(str(movie)) as v:
            v.streams.video[0].thread_count=1
            for t,frame in enumerate(v.decode(video=0)):
                if t in times:
                    assert abs(float(frame.time)-t/10)<0.051
                    frames[t]=np.asarray(frame.to_image().resize((224,224),Image.Resampling.BICUBIC))
                if len(frames)==len(times):break
        d[view]=np.stack([frames[t] for t in times])
    np.savez(out.with_suffix('.part.npz'),**d)
    out.with_suffix('.part.npz').replace(out)

if __name__=='__main__':
    if not Path('split.json').exists():audit()
    Path('frames').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for j,_ in enumerate(pool.map(extract,json.loads(Path('split.json').read_text())['windows'].items()),1):
            if j%50==0:print('frames',j,flush=True)
    Path('frames.done').touch()
    print('frames done')
