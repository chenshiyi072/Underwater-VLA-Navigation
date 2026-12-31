import sys
sys.path.insert(0,'../oft6_v1')
from prepare import *
out=Path('NAV-01')
s=json.load(open('split.json'))
def ids(k):return [r['episode_index'] for r in strata(k) if r['scene']=='goto_charge_station']
ls=ids('train')
tr=sorted(set(ls)&set(s['pool']))
va=sorted(set(ls)&set(s['val']))
te=ids('test')
assert (len(tr),len(va),len(te))==(80,20,30) and set(tr).isdisjoint(va)
a={i:arrays('train',i)[0].astype('float32') for i in ls}
x=np.concatenate([a[i] for i in tr])
assert np.isfinite(x).all() and sum(map(len,a.values()))==13371
doc=dict(train=tr,val=va,test=te,frames=len(x),task='Go to the charge station',q01=np.quantile(x,.01,0).tolist(),q99=np.quantile(x,.99,0).tolist())
print(tr,va,te,len(x))
print(doc["q01"],doc["q99"])
(out/'split.json').write_text(json.dumps(doc,indent=1))
np.savez(out/'actions.npz',**{str(i):v for i,v in a.items()})
def extract(i):
 p=out/f'{i}.npy'
 if p.exists():return
 y=np.lib.format.open_memmap(out/f'{i}.part',mode='w+',dtype='uint8',shape=(len(a[i]),2,224,224,3))
 for j,view in enumerate(['ego','wrist']):
    with av.open(str(base/'train'/f'videos/chunk-{i//1000:03}/observation.images.{view}/episode_{i:06}.mp4')) as v:
        v.streams.video[0].thread_count=1
        for t,f in enumerate(v.decode(video=0)):
            assert abs(float(f.time)-t/10)<.051
            y[t,j]=np.asarray(f.to_image().resize((224,224),Image.Resampling.BICUBIC))
        assert t+1==len(y)
 del y
 (out/f'{i}.part').replace(p)
with ProcessPoolExecutor(3) as ex:
 for i,_ in enumerate(ex.map(extract,ls)):print(i+1)
(out/'ready').touch()

