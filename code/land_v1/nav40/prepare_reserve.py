import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import json,hashlib,re,math,os
sys.path.insert(0,str(resources.U0_ENV/'ros_ws/src/bluerov2_control/mapper'))
import astar as a
import numpy as np
base=Path('nav40/reserve')
assert not (base/'protocol.json').exists()
p=json.loads(Path('nav40/protocol.json').read_text())
assert json.loads(Path('nav40/scenes/19/init.json').read_text())['scene_seed']==2026122919
assert hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()==p['generator_sha256']
p['rejected'].append([2026122919,'pre-action physical mesh intersection with solar_panel2, see diagnostics/check19.log'])
p['replacement']={'19':2026122941}
c=a.SCENARIO_CONFIGS['lake']
seed=2026122940
for ep in [19]:
 d=base/'scenes'/str(ep);d.mkdir(parents=True,exist_ok=True)
 for trial in range(1):
  seed+=1
  m=a.ScenarioManager({'scn':c['scn']},{**a.COMMON_FEATURES,**c},[],c['obstacle_shapes'],c['env_obj_file'])
  m.paths['scn']=str((d/'lake.scn').resolve())
  save=np.save
  np.save=lambda f,x:save(d/'path.npy',x)
  try:
   path=m.run(seed=seed)
   if len(path)<2 or not np.allclose(path[-1][:3],[0,-6,.3]):raise ValueError('invalid endpoint')
   scn=(d/'lake.scn').read_text()
   pos,ori=[np.fromstring(re.search('arg name="'+key+'" value="([^"]+)',scn)[1],sep=' ') for key in ['position','orientation']]
   assert abs(pos[2]-.3)<.001 and abs(pos[0])<=5 and abs(pos[1])<=6
   if abs(math.remainder(ori[2]-math.atan2(-6-pos[1],-pos[0]),2*math.pi))>.005:raise ValueError('initial yaw')
   assert np.allclose(path,np.load(d/'path.npy'))
   break
  except (IndexError,UnboundLocalError,ValueError) as e:p['rejected'].append([seed,str(e)])
  finally:np.save=save
 else:raise RuntimeError(ep)
 doc=dict(scene_seed=seed,noise_seed=42+ep,path=path,position=pos.tolist(),yaw=ori[2])
 (d/'init.json').write_text(json.dumps(doc))
 p['scenes'][str(ep)]={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ['lake.scn','init.json','path.npy']}
 print('SCENE',ep,seed,pos,round(math.dist(pos,[0,-6,.3]),2))
assert len(set(v['lake.scn'] for v in p['scenes'].values()))==40
(base/'protocol.json').write_text(json.dumps(p,indent=2))
print('reject',p['rejected'])
