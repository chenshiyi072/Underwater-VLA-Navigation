set -eu
exec 8>.queue.lock
flock -n 8
test ! -s nav-pi0.5-03/train.jsonl
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LAND_RUN_ID=land_v1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lab u0 python -u nav-pi0.5-03/train.py nav-pi0.5-03 >> logs/nav-pi0.5-03.log 2>&1
