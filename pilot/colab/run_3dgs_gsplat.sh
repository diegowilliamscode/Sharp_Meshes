#!/usr/bin/env bash
# Train stock 3DGS (gsplat v1.5.3 simple_trainer, "default" densification) on a metric
# COLMAP workspace, then fuse rendered depths into a TSDF mesh in meters with the same
# settings as run_2dgs_pod.sh. Expects torch 2.4.x + CUDA 12.4 on Python 3.10 (see notebook).
# Usage: bash run_3dgs_gsplat.sh <input_dir with images/ and sparse/0/> <output_run_dir>
set -euo pipefail
INPUT=$(realpath "$1")
RUN=$2
if [ -e "$RUN/model" ]; then echo "Refusing to overwrite $RUN/model" >&2; exit 1; fi
mkdir -p "$RUN"
RUN=$(realpath "$RUN")
HERE=$(cd "$(dirname "$0")" && pwd)
exec > >(tee -a "$RUN/run.log") 2>&1

GSPLAT_TAG=v1.5.3
GSPLAT_WHL=${GSPLAT_WHL:-pt24cu124}  # prebuilt wheel tag (Python 3.10 only); "jit" = PyPI package, CUDA compiled on first use
TEST_EVERY=${TEST_EVERY:-8}
DEPTH_TRUNC=${DEPTH_TRUNC:-1.0}
VOXEL=${VOXEL:-0.002}
SDF_TRUNC=${SDF_TRUNC:-0.01}
WORK=${WORK:-/content/gsplat}

t() { date +%s; }
T0=$(t)
nvidia-smi -L | tee "$RUN/gpu.txt"
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$RUN/gpu_mem_mib.log" 2>/dev/null || true; sleep 5; done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

# ---- environment (skipped when already installed) ----
# Bare containers (e.g. the Nautilus pytorch image) lack git and the GL/OpenMP libraries open3d needs.
if ! command -v git > /dev/null && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then
  apt-get update -qq && apt-get install -y -qq git libgl1 libglib2.0-0 libgomp1 > /dev/null
fi
if [ ! -d "$WORK" ]; then
  git clone -q --branch "$GSPLAT_TAG" --depth 1 https://github.com/nerfstudio-project/gsplat.git "$WORK"
fi
if ! python -c "import gsplat, fused_ssim, pycolmap, nerfview" 2> /dev/null; then
  if [ "$GSPLAT_WHL" = jit ]; then
    pip install -q ninja "gsplat==1.5.3"
  else
    pip install -q "gsplat==1.5.3+${GSPLAT_WHL}" --index-url https://docs.gsplat.studio/whl --extra-index-url https://pypi.org/simple
  fi
  grep -v -E 'fused-bilagrid|fused-ssim' "$WORK/examples/requirements.txt" > /tmp/gsplat_requirements.txt
  pip install -q -r /tmp/gsplat_requirements.txt
  if ! pip install -v --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5" > "$RUN/build_fused_ssim.log" 2>&1; then
    echo "=== fused-ssim build failed; last 40 lines of $RUN/build_fused_ssim.log ===" >&2; tail -40 "$RUN/build_fused_ssim.log" >&2; exit 1
  fi
  pip install -q open3d==0.19.0 "numpy<2"  # open3d pulls numpy 2, which breaks the pycolmap fork gsplat uses
fi
T_ENV=$(t)
# Importing gsplat.csrc compiles the CUDA kernels when no prebuilt wheel was used.
python -c "import gsplat, torch; from gsplat.cuda._backend import _C; assert _C is not None; print('gsplat', gsplat.__version__, 'torch', torch.__version__)" | tee "$RUN/versions.txt"
pip freeze > "$RUN/pip_freeze.txt"

# ---- train (same 8-fold holdout as 2DGS --eval; held-out metrics in model/stats) ----
cd "$WORK/examples"
python simple_trainer.py default --data_dir "$INPUT" --data_factor 1 --result_dir "$RUN/model" \
  --test_every "$TEST_EVERY" --disable_viewer --disable_video \
  --eval_steps 7000 30000 --save_steps 30000 --save_ply --ply_steps 30000
# Keep the trained splat: standard 3DGS PLY (viewers, Isaac/NuRec conversion) next to the checkpoint.
ls "$RUN"/model/ply/*.ply > /dev/null || { echo "no splat PLY was written" >&2; exit 1; }
T_TRAIN=$(t)

# ---- mesh (bounded TSDF in meters, train views, 2DGS-matched settings) ----
python "$HERE/fuse_gsplat_depth.py" --data_dir "$INPUT" --ckpt "$RUN/model/ckpts/ckpt_29999_rank0.pt" \
  --gsplat_examples "$WORK/examples" --out "$RUN/mesh" --test_every "$TEST_EVERY" \
  --voxel "$VOXEL" --sdf_trunc "$SDF_TRUNC" --depth_trunc "$DEPTH_TRUNC"
T_MESH=$(t)

PEAK=$(sort -n "$RUN/gpu_mem_mib.log" 2>/dev/null | tail -1 || echo NA)
cat > "$RUN/timing.json" <<EOF
{"setup_seconds": $((T_ENV - T0)), "train_seconds": $((T_TRAIN - T_ENV)), "mesh_seconds": $((T_MESH - T_TRAIN)),
 "peak_gpu_mem_mib": "${PEAK}", "depth_trunc_m": ${DEPTH_TRUNC}, "voxel_size_m": ${VOXEL}, "sdf_trunc_m": ${SDF_TRUNC},
 "test_every": ${TEST_EVERY}, "input": "${INPUT}", "gsplat_tag": "${GSPLAT_TAG}"}
EOF
cat "$RUN/timing.json"
cat "$RUN"/model/stats/val_step29999.json 2>/dev/null || true
echo DONE
