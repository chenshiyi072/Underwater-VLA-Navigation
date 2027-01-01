"""Offline validation of code, episode IDs and evaluation inputs."""
import csv
import json
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lab = root / 'code/land_v1'

def read(path):
    return json.loads(path.read_bytes())

def check_hash(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch in {path}')

for folder in ['analysis', 'code', 'scripts']:
    for path in (root / folder).rglob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
compile((root / 'reproduce.py').read_bytes(), 'reproduce.py', 'exec')
split = read(lab / 'NAV-01/split.json')
for key, count in [('train', 80), ('val', 20), ('test', 30)]:
    if len(split[key]) != count or len(set(split[key])) != count:
        raise ValueError(key)
if set(split['train']) & set(split['val']):
    raise ValueError('Overlapping train and validation IDs')
protocol = read(root / 'nav40/protocol.json')
if set(protocol['scenes']) != set(map(str, range(1, 41))):
    raise ValueError('Expected scene IDs 1 through 40')
for scene, files in protocol['scenes'].items():
    for name, digest in files.items():
        check_hash(root / 'nav40/scenes' / scene / name, digest)
for name in ['nav40', 'author40', 'pi15eval', 'u15eval']:
    check_hash(lab / name / 'ros_gr00t_bridge.py', protocol['bridge_sha256'])
    if '__SCENE_PATH__' not in (lab / name / 'template.launch').read_text(encoding='utf8'):
        raise ValueError(name)
with (root / 'configs/groups.csv').open(encoding='utf-8-sig') as f:
    ids = {row['source_id'] for row in csv.DictReader(f)}
expected = set(read(root / 'nav40/groups.json')) | {'nav-u0-07','nav-u0-08','nav-pi0.5-05','nav-pi0.5-06','author-U0'}
if ids != expected:
    raise ValueError(ids ^ expected)
for group in ids - {'author-U0'}:
    if not (lab / group / 'run.sh').is_file():
        raise FileNotFoundError(group)
# A ten-epoch audit export cannot substitute for a continuation plan.
parents = {
    'nav-pi0.5-03': ('NAV-01', 10),
    'nav-pi0.5-04': ('nav-pi0.5-2', 10),
    'nav-pi0.5-05': ('nav-pi0.5-03', 15),
    'nav-pi0.5-06': ('nav-pi0.5-04', 15),
    'nav-u0-07': ('nav-u0-06', 15),
    'nav-u0-08': ('nav-u0-03', 15),
}
for group, (parent, epochs) in parents.items():
    plan = read(lab / group / 'plan.json')
    if plan.get('source_group') != parent or plan.get('epochs') != epochs:
        raise ValueError(f'Unexpected resume plan: {group}')
    if plan['source_step'] <= 0 or len(bytes.fromhex(plan['source_sha256'])) != 32:
        raise ValueError(f'Invalid source checkpoint: {group}')
print('OK | split 80/20/30 | 40 scenes | 4 bridges | 15 groups | 6 resume plans')
