from pathlib import Path
from offline import Policy,area,task,read,dump,manifest
import os,sys,json,time,torch,json_numpy,traceback,numpy as np
from PIL import Image
from http.server import BaseHTTPRequestHandler,HTTPServer
group=sys.argv[1]
folder=area/'live'/group
assert Path(group,'best.pt').stat().st_size==manifest[group]['bytes']
net=Policy(group)
dest=None
rng=torch.Generator()
serial=0
fields='joint_pos pwm joint_v dvl_v imu_av imu_la pressure dvl_h'.split()
def predict(pair,state):
    net.set('live',pair[None],state[None])
    noise=torch.randn(1,16,32,generator=rng)
    return net.predict(['live_0'],noise)[0]
for _ in range(3):predict(np.zeros((2,240,320,3) if group=="nav-u0-06" else (2,224,224,3),np.uint8),np.zeros(29,np.float32))
dump(folder/'load.json',dict(group=group,checkpoint=manifest[group],fields=fields,started=time.time(),pid=os.getpid()))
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
                rng.manual_seed(42+ep)
            imgs=[Image.fromarray(np.asarray(obs['video.'+k][0],dtype=np.uint8)) for k in ('ego','wrist')]
            rgb=np.stack([np.asarray(im if group=="nav-u0-06" else im.resize((224,224),Image.Resampling.BICUBIC)) for im in imgs])
            state=np.concatenate([np.asarray(obs['state.'+k],dtype=np.float32).reshape(-1) for k in fields])
            assert state.shape==(29,) and np.isfinite(state).all()
            start=time.perf_counter()
            a=predict(rgb,state)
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

