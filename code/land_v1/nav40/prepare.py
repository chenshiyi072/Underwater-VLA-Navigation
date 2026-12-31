import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nav_paths as resources
import json,hashlib,re,math,os
sys.path.insert(0,str(resources.U0_ENV/'ros_ws/src/bluerov2_control/mapper'))
import astar as a
import numpy as np
base=Path('nav40')
assert not (base/'protocol.json').exists()
p={'environment': 'Stonefish lake, original meshes, continuous, /use_sim_time=false, simulation_rate=100', 'bridge': 'ros_gr00t_bridge.py ROSGr00tBridge.run, try_inference and step', 'nominal_command_hz': 12, 'chunk': 16, 'execute': 16, 'seed': '42+episode', 'clock': 'monotonic from instruction after 15 s simulator startup', 'limit_m': 1.0, 'yaw_limit_rad': 3.14, 'stop_on_simulator_failure': True, 'base_scenes': 'nav40/scenes/1..40', 'server': 'single window eager BF16, batch 1, independent session per model', 'bridge_sha256': 'c155a5d3e1f8d0e6bf9b7abf14d76879bf2403d4bdb3c285809bdbb63d618560', 'timeout_wall_seconds': 180, 'check_every_wall_s': 0.5, 'scene_seed_base': 2026122900, 'rejected': [], 'mapping': 'U0env lake; fresh seeds, common scenes, fixed charging station', 'generator_sha256': '2f404aa1f7ee5e1d8f4b964da90a2e03525b75d688d17be16c4cd5e7a22e58db'}
p.update(base_scenes='nav40/scenes/1..40',scenes={},timeout_wall_seconds=180,clock='monotonic from instruction after 15 s simulator startup',check_every_wall_s=.5,scene_seed_base=2026122900,seed='42+episode',rejected=[],mapping='U0env lake; fresh seeds, common scenes, fixed charging station',generator_sha256=hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest())
c=a.SCENARIO_CONFIGS['lake']
seed=p['scene_seed_base']
for ep in range(1,41):
 d=base/'scenes'/str(ep);d.mkdir(parents=True,exist_ok=True)
 for trial in range(200):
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
