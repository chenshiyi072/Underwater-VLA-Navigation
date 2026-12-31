#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../code/land_v1"
export PATH="$(realpath ..):$PATH"
area=${1:-nav40}
case "$area" in
  nav40) exec bash nav40/run.sh ;;
  author40) groups=() ;;
  pi15eval) groups=(nav-pi0.5-05 nav-pi0.5-06) ;;
  u15eval) groups=(nav-u0-07 nav-u0-08) ;;
  *) echo "Expected nav40, author40, pi15eval or u15eval" >&2; exit 2 ;;
esac
exec 8>.queue.lock
flock -n 8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for folder in nav40 "$area"; do
  test -d "$folder/scenes" || cp -r ../../nav40/scenes "$folder/"
  test -f "$folder/protocol.json" || cp ../../nav40/protocol.json "$folder/"
done
for group in "${groups[@]}"; do
  lab u0 python "$area/verify.py" "$group"
done
lab u0 python "$area/gate.py"
exec lab u0 python -u "$area/live.py"
