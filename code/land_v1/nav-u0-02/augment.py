"""Call u0-openpi on CPU for the entire effective batch before microbatching."""
import json,socket,hashlib,time,os,importlib.metadata as md
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from openpi.models import model
out=Path(__file__).resolve().parent
src=out.parent/'NAV-01'
spec=json.loads((src/'split.json').read_text())
frames={str(i):np.load(src/f'{i}.npy',mmap_mode='r') for i in spec['train']}
train_key,_=jax.random.split(jax.random.key(42))
cams=('base_0_rgb','left_wrist_0_rgb')
assert jax.default_backend()=='cpu'
@jax.jit
def augment(x,step):
    key=jax.random.split(jax.random.fold_in(train_key,step-1),3)[0]
    x=x.astype(jnp.float32)/127.5-1
    obs=model.Observation(images={k:x[:,idx] for idx,k in enumerate(cams)},image_masks={},state=jnp.zeros((len(x),32)))
    result=model.preprocess_observation(key,obs,train=True,image_keys=cams)
    return jnp.stack([result.images[k] for k in cams],axis=1)
def get(batch):
    return np.stack([frames[i][t] for i,t in batch])
def apply(x,step):
    y=np.asarray(augment(x,step))
    assert y.shape==x.shape and np.isfinite(y).all() and y.dtype==np.float32
    return np.ascontiguousarray(y)
base=[json.loads(r)['windows'] for r in (src/'train.jsonl').read_text().splitlines()]
assert len(base)==860 and set(map(len,base))=={64,21}
x=get(base[0])
y=apply(x,1)
t=time.monotonic()
assert np.array_equal(y,apply(x,1))
delay=time.monotonic()-t
assert not np.array_equal(y,apply(x,2))
diff=np.abs(y-(x.astype(np.float32)/127.5-1)).mean(axis=(0,2,3,4))
assert (diff>0).all()
apply(get(base[171]),172)
audit=dict(source=model.__file__,sha256=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
           jax=jax.__version__,augmax=md.version('augmax'),backend='cpu',scope='train only',
           input='NAV-01 cached 224x224 BICUBIC',cameras=cams,seed=42,first_image_batch_mae=diff.tolist(),
           first_step_sha256=hashlib.sha256(y).hexdigest(),same_seed_reproducible=True,seconds=delay)
print(audit,flush=True)
(out/'augmentation.json').write_text(json.dumps(audit,indent=2))
del x,y
sock=out/'augment.sock'
sock.unlink(missing_ok=True)
try:
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(sock))
        os.chmod(sock,0o600)
        server.listen(1)
        server.settimeout(480)
        conn,_=server.accept()
        with conn,conn.makefile('rb') as stream:
            conn.settimeout(600)
            for step,packet in enumerate(stream,1):
                request=json.loads(packet)
                assert request==[step,base[step-1]],step
                t=time.monotonic()
                y=apply(get(request[1]),step)
                conn.sendall(memoryview(y).cast('B'))
                print(step,len(y),round(time.monotonic()-t,4),hashlib.sha256(y).hexdigest()[:16],flush=True)
                del y
finally:
    sock.unlink(missing_ok=True)
