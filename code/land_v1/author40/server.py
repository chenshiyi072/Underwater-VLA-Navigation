import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import hashlib,random,collections
import json
area=Path('author40').resolve()
task='Go to the charge station'
manifest=json.loads((area/'training_verified.json').read_bytes())['groups']
def dump(p,v):p.write_text(json.dumps(v,indent=2))
import os,json,time,torch,json_numpy,traceback,numpy as np
from PIL import Image
from http.server import BaseHTTPRequestHandler,HTTPServer
group=sys.argv[1]
folder=area/'live'/group
os.chdir(str(resources.U0_MODEL))
sys.path.insert(0,str(resources.U0_MODEL))
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy,COMPUTE_DTYPE
from gr00t.eval.http_server import HTTPInferenceServer
import numpy as np,torch
from PIL import Image
path=resources.U0_FINAL
config=load_data_config('u0_bot')
assert torch.cuda.is_available()
policy=Gr00tPolicy(model_path=str(path),modality_config=config.modality_config(),
    modality_transform=config.transform(),embodiment_tag='new_embodiment',denoising_steps=4,device='cuda')
meta=dict(model='author U0',path=str(path),config_sha256=hashlib.sha256((path/'config.json').read_bytes()).hexdigest(),
    dtype=str(COMPUTE_DTYPE),data_config='u0_bot',embodiment='new_embodiment',denoising_steps=4,
    devices=dict(collections.Counter(str(p.device) for p in policy.model.parameters())),gpu=torch.cuda.get_device_name(),
    seed=42,horizon=16)
print(meta,flush=True)
def matrix(result):
    a=result[0] if isinstance(result,(list,tuple)) else result
    m=np.concatenate([np.asarray(a[k]).reshape(-1,n) for k,n in [('action.joint_pos',5),('action.pwm',8)]],axis=1)
    assert m.shape==(16,13) and np.isfinite(m).all(),m.shape
    return m.tolist()
dest=None
serial=0
fields='joint_pos pwm joint_v dvl_v imu_av imu_la pressure dvl_h'.split()
def predict(obs):
    return np.asarray(matrix(policy.get_action({k:v for k,v in obs.items() if k.startswith(('state.','annotation.','video.'))})))
probe={'state.'+k:np.zeros((1,n),np.float32) for k,n in zip(fields,[5,8,5,3,3,3,1,1])}
probe.update({'video.'+k:np.zeros((1,240,320,3),np.uint8) for k in ['ego','wrist']})
probe['annotation.human.action.task_description']=[task]
for i in range(3):
    torch.manual_seed(42)
    y=predict(probe)
    if i:np.testing.assert_allclose(y,ref,atol=1e-5)
    ref=y
dump(folder/'load.json',dict(group=group,checkpoint=manifest[group],fields=fields,started=time.time(),pid=os.getpid(),meta=meta,warmup=ref.tolist()))
class Handler(BaseHTTPRequestHandler):
    def reply(self,x):
        b=json.dumps(x,allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):self.reply(dict(group=group,pid=os.getpid(),requests=serial))
    def do_POST(self):
        global dest,serial
        if self.path!='/act':return self.send_error(404)
        ts=time.time()
        try:
            obs=json_numpy.loads(self.rfile.read(int(self.headers['Content-Length'])))['observation']
            assert obs['annotation.human.action.task_description']==[task]
            ep,attempt=int(obs['episode']),int(obs['attempt'])
            assert 1<=ep<=40 and 1<=attempt<=4
            path=folder/str(ep)/str(attempt)
            if path!=dest:
                assert not (path/'requests.jsonl').exists()
                dest=path
                serial=0
                torch.manual_seed(42+ep);np.random.seed(42+ep);random.seed(42+ep)
            imgs=[Image.fromarray(np.asarray(obs['video.'+k][0],dtype=np.uint8)) for k in ('ego','wrist')]
            state=np.concatenate([np.asarray(obs['state.'+k],dtype=np.float32).reshape(-1) for k in fields])
            assert state.shape==(29,) and np.isfinite(state).all()
            start=time.perf_counter()
            a=predict(obs)
            ms=(time.perf_counter()-start)*1000
            serial+=1
            rec=dict(index=serial,time=ts,latency=time.time()-ts,model_ms=ms,actions=a.tolist(),state=state.tolist(),gpu_peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            with (dest/'requests.jsonl').open('a') as f:print(json.dumps(rec),file=f)
            for k,im in zip(('ego','wrist'),imgs):
                im.save(dest/f'{k}_{serial:04d}.jpg',quality=94)
            self.reply([{'action.joint_pos':a[:,:5].tolist(),'action.pwm':a[:,5:].tolist()},{}])
        except Exception as e:
            traceback.print_exc()
            self.send_error(500,str(e))
server=HTTPServer(('127.0.0.1',18024),Handler)
print('ready',group,os.getpid())
server.serve_forever()

