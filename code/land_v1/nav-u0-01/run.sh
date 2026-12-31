set -eu
test "${1:-}" = --train || exit 2
exec 8>.queue.lock
flock -n 8
test ! -s nav-u0-01/train.jsonl
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LAND_RUN_ID=land_v1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lab u0 python -u nav-u0-01/train.py --train >> logs/nav-u0-01.log 2>&1
