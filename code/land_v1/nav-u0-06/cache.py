import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import numpy as np,av
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
base=resources.USIM
out=Path('nav-u0-06/rgb')
out.mkdir(exist_ok=True)
a={int(k):v for k,v in np.load('NAV-01/actions.npz').items()}
ls=list(a)
assert len(ls)==100
def extract(i):
 p=out/f'{i}.npy'
 if p.exists():return
 y=np.lib.format.open_memmap(out/f'{i}.part',mode='w+',dtype='uint8',shape=(len(a[i]),2,240,320,3))
 for j,view in enumerate(['ego','wrist']):
    with av.open(str(base/'train'/f'videos/chunk-{i//1000:03}/observation.images.{view}/episode_{i:06}.mp4')) as v:
        v.streams.video[0].thread_count=1
        for t,f in enumerate(v.decode(video=0)):
            assert abs(float(f.time)-t/10)<.051
            y[t,j]=np.asarray(f.to_image())
        assert t+1==len(y)
 del y
 (out/f'{i}.part').replace(p)
with ProcessPoolExecutor(3) as ex:
 for i,_ in enumerate(ex.map(extract,ls)):print(i+1)
(out/'ready').touch()

