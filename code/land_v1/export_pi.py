"""Read the local Orbax model in bounded slices. No JAX allocation on the training GPU."""
from pathlib import Path
import json,numpy as np, tensorstore as ts
import land_config as land,sys
base=land.require_model('pi')
if sys.argv[1:]==['--local-scratch']:
    local=Path('.convert_input').resolve()
    assert (local/'_METADATA').read_bytes()==(base/'_METADATA').read_bytes()
    base=local
dest=Path('pi_weights')
dest.mkdir(exist_ok=True)
data=json.loads((base/'_METADATA').read_text())['tree_metadata']
summary={}
for v in data.values():
    name='.'.join(x['key'] for x in v['key_metadata'])
    arr=ts.open(dict(driver='zarr',kvstore=dict(driver='ocdbt',base=base.as_uri()+'/',path=name+'/')),open=True).result()
    path=dest/(name.removeprefix('params.').removeprefix('PaliGemma.').removesuffix('.value')+'.npy')
    print(path,arr.shape,arr.dtype,flush=True)
    summary[path.name]=dict(shape=list(arr.shape),dtype=str(arr.dtype))
    if path.exists():continue
    temp=path.with_suffix('.part')
    sample=np.empty((),dtype=arr.dtype.numpy_dtype)
    dt='uint16' if str(sample.dtype)=='bfloat16' else sample.dtype
    out=np.lib.format.open_memmap(str(temp),mode='w+',dtype=dt,shape=arr.shape)
    n=max(1,536870912//(sample.nbytes*int(np.prod(arr.shape[1:]))))
    for i in range(0,arr.shape[0],n):
        x=arr[i:min(i+n,arr.shape[0])].read().result()
        out[i:i+n]=x.view(dt)
    out.flush()
    del out
    temp.replace(path)
(dest/'summary.json').write_text(json.dumps(summary,indent=1))
