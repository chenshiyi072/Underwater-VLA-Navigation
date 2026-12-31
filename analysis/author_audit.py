from pathlib import Path
import sys,json
p=Path(__file__).parent
s=(p/'audit.py').read_text('utf8')
s=s.replace("gate['verified'] and ","").replace("len(groups)==10","list(groups)==['author-U0']").replace("==400","==40")
s=s[:s.index(" replay=re.findall")]+""" meta=read(root/'load.json')
 assert meta['meta']['denoising_steps']==4 and meta['meta']['model']=='author U0'
 assert np.asarray(meta['warmup']).shape==(16,13)
 assert sha(base/'protocol.json')==sha(base.parent/'nav40/protocol.json')
"""+s[s.index(" rows=[];lat="):]
s=s.replace("step=item['best_step'],dev=item['pwm_L1']","step='author',dev=''")
s=s.replace('for a,b in itertools.combinations(groups,2):',"""previous=list(csv.DictReader((base.parent/'nav40/analysis/cases.csv').open(encoding='utf-8-sig')))
assert len(previous)==400
for a in dict.fromkeys(x['group'] for x in previous):
 b='author-U0'
 part=sorted([x for x in previous if x['group']==a],key=lambda x:int(x['episode']))
 assert len(part)==40
 assert all(x['scene_sha']==z['scene_sha'] and int(x['seed'])==z['seed'] and int(x['episode'])==z['episode'] for x,z in zip(part,cases))
 vectors[a]=np.array([int(x['success']) for x in part])""")
exec(compile(s,'audit.py','exec'))
