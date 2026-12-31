"""Serial, restartable Stonefish campaign. Retain each infrastructure attempt."""
import json,os,shutil,sys,subprocess as sp,time,signal,hashlib,urllib.request,math
from pathlib import Path
from contextlib import contextmanager
import numpy as np
area=Path('author40')
live=area/'live'
live.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def dump(p,data):
    t=p.with_suffix('.part')
    t.write_text(json.dumps(data,indent=2,allow_nan=False))
    t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(area/'protocol.json')
def logs(p):return [json.loads(x) for x in p.read_text().splitlines()]
def alive(s):
    if s.poll()!=None:return False
    try:
        with urllib.request.urlopen('http://127.0.0.1:18024/',timeout=2) as r:
            reply=json.load(r)
        return reply['group']==name and reply['pid']==s.pid
    except Exception:return False
def stop(p,sig=signal.SIGTERM):
    if p is None or p.poll()!=None:return
    try:
        os.killpg(p.pid,sig)
        try:p.wait(timeout=32)
        except sp.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait(timeout=10)
    except ProcessLookupError:pass
def spawn(args,path,env=None):
    with path.open('a') as f:
        return sp.Popen(args,stdout=f,stderr=sp.STDOUT,env=env,start_new_session=True)
def launch_server():
    proc=spawn([sys.executable,'-u',str(area/'server.py'),name],folder/'server.log')
    try:
        for _ in range(240):
            if alive(proc):return proc
            if proc.poll()!=None:break
            time.sleep(1)
        raise RuntimeError('server startup failed, check '+str(folder/'server.log'))
    except BaseException:
        stop(proc)
        raise
def run_case(ep,attempt,d):
    source=area/'scenes'/str(ep)
    for f,h in protocol['scenes'][str(ep)].items():
        shutil.copyfile(source/f,d/f)
        assert sha(d/f)==h==sha(source/f)
    original=area/'template.launch'
    launch=original.read_text().replace('__SCENE_PATH__',str(d.resolve()/'lake.scn'))
    assert str(d.resolve()/'lake.scn') in launch
    (d/'nav.launch').write_text(launch)
    env=dict(os.environ)
    port=str(12230+ep*5+attempt)
    env['ROS_MASTER_URI']='http://127.0.0.1:'+port
    scene=control=gpu=None
    try:
        scene=spawn(['lab','ros','roslaunch','-p',port,str(d.resolve()/'nav.launch'),'resolution:=960 600','gui_scale:=1'],d/'scene.log',env)
        env['NAV40_READY']=str(time.monotonic()+15)
        time.sleep(3)
        gpu=spawn(['nvidia-smi','--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,power.limit','--format=csv,noheader,nounits','-l','1'],d/'gpu.csv')
        control=spawn(['lab','ros','python','-u',str(area/'control.py'),str(ep),str(attempt),str(d)],d/'control.log',env)
        while control.poll()==None:
            time.sleep(1)
            if (d/'result.json').exists():continue
            if scene.poll()!=None or server.poll()!=None:raise RuntimeError('simulator or inference service exited before result')
            t=d/'trace.jsonl'
            if time.time()-(t if t.exists() else d/'control.log').stat().st_mtime>180:
                raise RuntimeError('no fresh simulation trajectory for 180 wall seconds')
        if not (d/'result.json').exists():raise RuntimeError('control exited before result')
        r=read(d/'result.json')
        if r['fault']:raise RuntimeError(str(r['fault']))
        if not r['success'] and r['wall']<179.9999:raise RuntimeError('incomplete wall interval')
        return r
    finally:
        stop(control,signal.SIGINT)
        stop(gpu)
        stop(scene,signal.SIGINT)
def validate(ep,d,r):
    assert r['episode']==ep and r['fault']==None
    assert r['success'] or r['wall']>=179.9999
    tgt=np.load(d/'path.npy')[-1]
    t=logs(d/'trace.jsonl')
    assert all(z['wall']<w['wall'] for z,w in zip(t,t[1:]))
    assert r['success']==any(math.dist(z['xyz'],tgt[:3])<=1 and abs(math.remainder(z['yaw']-tgt[3],2*math.pi))<=3.14 and z['observed']<=180 for z in t[1:])
    req=logs(d/'requests.jsonl')
    cmds=logs(d/'commands.jsonl')
    assert len(cmds)==r['commands'] and len(req)==r['requests']==len(logs(d/'latencies.jsonl'))
    hist=np.zeros((5,8),np.float32)
    for j,c in enumerate(cmds):
        assert (c['window'],c['offset'])==(j//16+1,j%16)
        a=req[j//16]['actions']
        assert len(a)==16
        hist[:-1]=hist[1:].copy()
        hist[-1]=a[j%16][5:]
        np.testing.assert_allclose(np.clip(.8*hist[-1]+.2*hist.mean(0),-1,1),c['pwm'],atol=1e-6)
def status():
    results={}
    for g in groups:
        result=[read(f) for f in sorted((live/g).glob('*/accepted.json'))]
        results[g]=dict(completed=len(result),success=sum(bool(x['success']) for x in result),missing=[int(f.parent.name) for f in (live/g).glob('*/missing.json')])
    dump(live/'progress.json',results)
    return results
def interrupt(*a):raise KeyboardInterrupt()
signal.signal(signal.SIGTERM,interrupt)
groups=list(read(area/'training_verified.json')['groups'])
assert len(groups)==1
for name in groups:
    folder=live/name
    folder.mkdir(exist_ok=True)
    server=None
    try:
        for ep in range(1,41):
            case=folder/str(ep)
            case.mkdir(exist_ok=True)
            if (case/'accepted.json').is_file() or (case/'missing.json').is_file():continue
            for attempt in range(1,5):
                d=case/str(attempt)
                if (d/'fault.json').is_file():continue
                if (d/'result.json').exists():
                    r=read(d/'result.json')
                    if r.get('fault'):
                        dump(d/'fault.json',dict(fault=r['fault']))
                        continue
                else:
                    if d.exists():
                        dump(d/'fault.json',dict(fault='interrupted attempt without a result'))
                        continue
                    if server is None or not alive(server):
                        stop(server)
                        server=launch_server()
                    print(time.strftime('%F %T'),name,ep,attempt,'start',flush=True)
                    d.mkdir()
                    try:r=run_case(ep,attempt,d)
                    except RuntimeError as exc:
                        dump(d/'fault.json',dict(fault=str(exc)))
                        print('infrastructure failure',exc,flush=True)
                        time.sleep(5)
                        continue
                validate(ep,d,r)
                dump(case/'accepted.json',dict(r,attempt=attempt,group=name,sha256=protocol['scenes'][str(ep)]['lake.scn']))
                print('accepted',name,ep,attempt,r['success'],r['sim'],r['distance'],flush=True)
                break
            else:dump(case/'missing.json',dict(episode=ep,group=name,faults=[read(f) for f in sorted(case.glob('*/fault.json'))]))
            status()
    finally:stop(server)
final=status()
assert all(x['completed']==40 and not x['missing'] for x in final.values()),final
dump(live/'complete.json',final)

