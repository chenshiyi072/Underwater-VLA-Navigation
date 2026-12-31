from pathlib import Path
import json,sys,math,hashlib
p=Path(sys.argv[1])
r=lambda s:json.loads((p/s).read_text())
rows=lambda s:[json.loads(l) for l in (p/s).read_text().splitlines()]
tr=rows('train.jsonl')
va=rows('val.jsonl')
assert [v['windows'] for v in tr]==json.loads(Path('pi15_batches.json').read_text())[1720:]
assert r('done.json')['step']==2580 and len(tr)==860 and tr[-1]['epoch']==15
assert [v['step'] for v in va]==[1720+i for i in sorted(set(range(50,861,50))|set(range(172,861,172)))]
assert len(list(p.glob('pred_*.npz')))==23 and len(va)==22
assert min(va,key=lambda x:x['pwm_L1'])==r('best.json') and va[-1]==r('last.json')
assert all(math.isfinite(v['loss']) for v in tr)
assert all(math.isfinite(v["target_mse"]) and math.isclose(v["loss"],v["action_mse"]+v["target_mse"],rel_tol=1e-5) for v in tr)
assert r('initial.json')['sample']==json.loads(Path('nav-u0-03/initial.json').read_text())['sample']
assert any(k.startswith('h.target_model.') for k in r('gradients.json'))
weights={}
for key in ['best','last']:
 w=p/(key+'.pt')
 assert w.stat().st_size>4800000000
 h=hashlib.sha256()
 with w.open('rb') as f:
    for buf in iter(lambda:f.read(8388608),b''):h.update(buf)
 weights[key]=dict(step=r(key+'.json')['step'],pwm_L1=r(key+'.json')['pwm_L1'],sha256=h.hexdigest())
doc=dict(group=p.name,steps=2580,new_steps=len(tr),validations=len(va),weights=weights)
(p/'verify15.json').write_text(json.dumps(doc,indent=2))
print(doc)
