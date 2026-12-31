from pathlib import Path
import json,fcntl,hashlib,shutil
a=Path('nav40')
locks=[f.open('a') for f in [Path('.queue.lock'),Path('.nav_u0_pair.lock'),a/'live.lock']]
for f in locks:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
r=a/'reserve'
old=a/'archive_2026122919'
old.mkdir(exist_ok=True)
for f in ['protocol.json','training_verified.json','live.log','live/progress.json','prepare.log']:
 dest=old/f
 dest.parent.mkdir(exist_ok=True,parents=True)
 if not dest.exists():shutil.copy2(a/f,dest)
p=read(old/'protocol.json')
q=read(r/'protocol.json')
assert q['replacement']=={'19':2026122941}
assert [k for k in p['scenes'] if p['scenes'][k]!=q['scenes'][k]]==['19']
for f,h in q['scenes']['19'].items():assert sha(r/'scenes/19'/f)==h
groups=read(old/'training_verified.json')['groups']
assert len(groups)==10
for g in groups:
 case=a/'live'/g/'19'
 if (old/g).exists():case=old/g
 assert (case/'missing.json').is_file() and not (case/'accepted.json').exists()
 assert all(x.stat().st_size==0 for x in case.glob('*/commands.jsonl'))
 assert all((a/'live'/g/str(i)/'accepted.json').exists() for i in range(1,41) if i!=19)
assert not (a/'live/complete.json').exists()
for g in groups:
 if not (old/g).exists():(a/'live'/g/'19').rename(old/g)
if not (old/'scene').exists():(a/'scenes/19').rename(old/'scene')
shutil.copytree(r/'scenes/19',a/'scenes/19',dirs_exist_ok=True)
shutil.copy2(r/'protocol.json',a/'protocol.json')
if (a/'training_verified.json').exists():
 assert sha(a/'training_verified.json')==sha(old/'training_verified.json')
 (a/'training_verified.json').rename(old/'gate_before.json')
print('Reserve active. Revalidate all weights via run.sh.')
