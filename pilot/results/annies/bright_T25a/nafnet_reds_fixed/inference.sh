#!/usr/bin/env bash
set -euo pipefail
root=/data/sharp_meshes/annies_25ms_20261120_1703
cd "$root"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > gpu.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u pilot/deblur_nafnet.py data/raw/annies/bright_T25a/SR_2026-11-19_18-30-37 pilot/results/annies/bright_T25a/colmap restored_png --decoded-frames decoded --device cuda --checkpoint reds
