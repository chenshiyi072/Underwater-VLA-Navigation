"""Fetch the pinned public code when working from a source archive."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for name, dep in json.loads((root / 'dependencies.lock.json').read_bytes()).items():
    dest = root / 'third_party' / name
    if dest.exists() and any(dest.iterdir()):
        if not (dest / '.git').exists():
            raise SystemExit(f'Occupied folder: {dest}')
        head = subprocess.check_output(['git', '-C', dest, 'rev-parse', 'HEAD'], text=True).strip()
        if head != dep['commit']:
            raise SystemExit(f'Existing checkout differs: {dest}')
    else:
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', dep['url'], dest], check=True)
        subprocess.run(['git', '-C', dest, 'checkout', '--detach', dep['commit']], check=True)
    # Run on retries too, including ZIP installations made by earlier versions.
    subprocess.run(['git', '-C', dest, 'submodule', 'update', '--init', '--recursive'], check=True)
    print(name, dep['commit'])
