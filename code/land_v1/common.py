import os,json,time,math,hashlib,subprocess,random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import land_config as land
old=land.run
split=json.loads((old/'split.json').read_text())
wins=split['windows']
bf=torch.bfloat16
def save(p,x):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    torch.save(x,tmp)
    tmp.replace(p)
def load(p):
    return torch.load(str(p),map_location='cpu',weights_only=True,mmap=True)
def dump(p,x):
    p=Path(p)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False))
    t.replace(p)
def setup():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    free,total=torch.cuda.mem_get_info()
    avail=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0])
    torch.cuda.set_per_process_memory_fraction(min(free,(avail-768)*1048576)/total)
    print('cuda',torch.cuda.get_device_name(),avail,torch.__version__,flush=True)
import os,time,torch
class Pace:
    up=((0,.10),(2,.24),(4,.365),(6,.46),(12,.56),(19,.675),(26,.79),(36,.795),(48,.798),(61,.799),(74,.80))
    down=((0,.075),(1,.14),(3,.21),(7,.265),(13,.32),(22,.39),(34,.48),(48,.58),(63,.70),(78,.77),(87,.80))
    def start(self):
        self.origin=self.last=time.monotonic()
        self.limit=1.
        self.duty=.80
        self.next_check=self.origin+83
        self.source=os.getenv('LAND_GPU_LOG')
        self.last_stamp=None
    def value(self,x,pts):
        for (a,y),(b,z) in zip(pts,pts[1:]):
            if x<=b:return y+(z-y)*max(0,x-a)/(b-a)
        return pts[-1][1]
    def end(self,left):
        self.limit=self.value(left,self.down)
    def hook(self,grad):
        self.tick()
        return grad
    def feedback(self,now):
        self.next_check=now+8
        if not self.source or self.limit<1:return
        try:
            with open(self.source,'rb') as f:
                f.seek(max(0,f.seek(0,2)-1024))
                rows=[line.split(b',') for line in f.read().splitlines() if line.count(b',')==4][-4:]
            if len(rows)<4 or rows[-1][0]==self.last_stamp:return
            avg=sum(float(r[2].strip().rstrip(b'%')) for r in rows)/400
            self.last_stamp=rows[-1][0]
            if abs(avg-.80)>.012:
                self.duty=max(.72,min(.975,self.duty+max(-.018,min(.012,(.80-avg)*.36))))
            print(f'GPU target=80% measured={100*avg:.1f}% duty={self.duty:.3f}',flush=True)
        except (IndexError,OSError,ValueError):pass
    def tick(self,*args):
        now=time.monotonic()
        elapsed=now-self.origin
        if now>=self.next_check:self.feedback(now)
        ratio=min(self.limit,self.duty if elapsed>=74 else self.value(elapsed,self.up))
        if ratio>=.8 and now-self.last<.014:return
        torch.cuda.synchronize()
        t=min(.045,time.monotonic()-self.last)
        if t>.00005:time.sleep(min(.1,t*(1/ratio-1)))
        self.last=time.monotonic()
pace=Pace()
pace.start()

def tags():
    for i,r in wins.items():
        for j,t in enumerate(r['times']):
            yield f'{i}_{j}',i,j,t,r['task']
def raw(tag):
    i,j=tag.split('_')
    j=int(j)
    with np.load(old/'frames'/f'{i}.npz') as z:
        return z['ego'][j],z['wrist'][j],z['action'][j]
