import os
from pathlib import Path
import sys,time,json,math,re,threading,collections
import numpy as np
import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray,String
from ros_gr00t_bridge import ROSGr00tBridge
ep=int(sys.argv[1])
attempt=int(sys.argv[2])
root=Path(sys.argv[3]).resolve()
assert not (root/'requests.jsonl').exists()
assert (root/'lake.scn').read_bytes()==(Path('author40/scenes')/str(ep)/'lake.scn').read_bytes()
init=np.fromstring(re.search('arg name="position" value="([^"]+)',(root/'lake.scn').read_text())[1],sep=' ')
target=np.load(root/'path.npy')[-1]
assert np.allclose(target,json.loads((root/'init.json').read_text())['path'][-1])
poses=(root/'poses.csv').open('w',buffering=1)
poses.write('monotonic,ros_stamp,x,y,z,yaw\n')
trace=(root/'trace.jsonl').open('x',buffering=1)
publog=(root/'commands.jsonl').open('x',buffering=1)
inf=(root/'latencies.jsonl').open('x',buffering=1)
now=time.monotonic
class Finished(Exception):pass
class Bridge(ROSGr00tBridge):
 def hand_image_callback(self,m):
  super().hand_image_callback(m)
  self.wrist_stamp=m.header.stamp.to_sec()
 def right_image_callback(self,m):
  super().right_image_callback(m)
  self.ego_stamp=m.header.stamp.to_sec()
 def odom(self,m):
  if self.end is not None:return
  mono=now()
  stamp=m.header.stamp.to_sec()
  p=m.pose.pose.position
  q=m.pose.pose.orientation
  yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.z*q.z+q.y*q.y))
  xyz=[p.x,p.y,p.z]
  dist=math.dist(xyz,target[:3])
  if not math.isfinite(dist) or not math.isfinite(yaw):self.fault='invalid odometry';return
  print(mono,stamp,*xyz,yaw,sep=',',file=poses)
  self.last=(mono,stamp,xyz,yaw)
  if self.start is not None:self.best=min(self.best,dist)
 def judge(self):
  for k in range(1,361):
   due=self.start+k*.5
   time.sleep(max(0,due-now()))
   if self.end is not None or self.fault:return
   obs,stamp,xyz,yaw=self.last
   mono=now()
   if mono-obs>1.0:
    self.fault='stale odometry at check';return
   sim=stamp-self.first[1]
   dist=math.dist(xyz,target[:3])
   dyaw=abs(math.remainder(yaw-target[3],2*math.pi))
   hit=dist<=1 and dyaw<=3.14 and obs<=self.start+180
   row=dict(wall=mono-self.start,scheduled=k*.5,observed=obs-self.start,mono=mono,sim=sim,stamp=stamp,xyz=xyz,yaw=yaw,distance=dist,dyaw=dyaw,success=bool(hit))
   print(json.dumps(row),file=trace,flush=True)
   if k%10==0 or hit:print('wall',row['wall'],'sim',sim,'distance',dist,'commands',len(self.pubs),flush=True)
   if hit or k==360:self.end=row;return
 def check(self):
  if self.end is not None:raise Finished()
  if self.fault:raise RuntimeError(self.fault)
  if now()-self.last[0]>1 and 'process has died' in (root/'scene.log').read_text(errors='replace'):
   raise RuntimeError('simulator process died')
  if now()-self.last[0]>10:raise RuntimeError('odometry stalled for 10 s')
 def try_inference(self):
  self.check()
  start=now()
  pose0=self.last
  stamps=[self.ego_stamp,self.wrist_stamp]
  a=super().try_inference()
  ready=now()
  if a is None or len(a['action.pwm'])!=16:raise RuntimeError('invalid server response')
  self.request+=1
  print(json.dumps(dict(index=self.request,observed=start,ready=ready,duration=ready-start,sim0=pose0[1]-self.first[1],sim1=self.last[1]-self.first[1],stamps=stamps)),file=inf)
  self.check()
  return a
 def step(self,a,i):
  self.check()
  super().step(a,i)
  pub=now()
  self.pubs.append(pub)
  print(json.dumps(dict(pub=pub,sim=self.last[1]-self.first[1],window=self.request,offset=i,pwm=self.obs['state.pwm'][0].tolist())),file=publog)
 def run(self):
  assert not rospy.get_param('/use_sim_time',False)
  assert self.action_horizon==16 and self.inference_rate==12
  self.start=self.end=self.fault=self.last=None
  self.progress=0
  self.next=.5
  self.request=0
  self.pubs=[]
  self.server_url='http://127.0.0.1:18024/act'
  self.obs['episode']=ep
  self.obs['attempt']=attempt
  time.sleep(max(0,float(os.environ['NAV40_READY'])-now()))
  self.task_callback(String(data='Go to the charge station'))
  sub=rospy.Subscriber('/bluerov2/odometry',Odometry,self.odom,queue_size=500,tcp_nodelay=True)
  for _ in range(1200):
   if self.last and now()-self.last[0]<.15 and self.pub_pwm.get_num_connections() and all(v is not None for v in self.obs.values()):break
   time.sleep(.05)
  else:raise RuntimeError('startup: '+str([k for k,v in self.obs.items() if v is None]))
  self.first=self.last
  assert math.dist(self.first[2],init)<.20,self.first
  self.best=math.dist(self.first[2],target[:3])
  print('ready',ep,self.first,self.best)
  self.start=now()
  print(json.dumps(dict(wall=0.,mono=self.start,sim=0.,stamp=self.first[1],xyz=self.first[2],yaw=self.first[3],distance=self.best,success=False)),file=trace)
  threading.Thread(target=self.judge,daemon=True).start()
  try:
   super().run()
   if not self.end:self.fault='bridge stopped'
  except Finished:pass
  except Exception as e:
   self.fault=repr(e)
  finally:
   self.pub_pwm.publish(Float64MultiArray(data=[0.]*8))
  if self.end is None:
   self.end=dict(sim=self.last[1]-self.first[1],wall=now()-self.start,xyz=self.last[2],distance=math.dist(self.last[2],target[:3]),success=False)
  r=dict(self.end,episode=ep,best=self.best,initial=self.first,initial_distance=math.dist(self.first[2],target[:3]),fault=self.fault,commands=len(self.pubs),requests=self.request,hz=(len(self.pubs)-1)/(self.pubs[-1]-self.pubs[0]) if len(self.pubs)>1 else None)
  (root/'result.json').write_text(json.dumps(r,indent=2))
  print('final',r)
  sub.unregister()
Bridge()
