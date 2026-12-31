#!/bin/bash
set -eu
exec 8>.queue.lock
flock -n 8
exec 9>nav40/live.lock
flock -n 9
if [ ! -f nav40/protocol.json ]; then
 cp -r ../../nav40/scenes nav40/
 cp ../../nav40/protocol.json nav40/
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lab u0 python nav40/gate.py
lab u0 python -u nav40/live.py
