#!/usr/bin/env bash
# Train BAD-Gaussians (WU-CVGL, ECCV 2024; nerfstudio 1.0.3 + gsplat 0.1.x) on one pass's ORIGINAL frames,
# export the splat, and map it into the metric COLMAP frame for pilot/colab/fuse_gsplat_depth.py.
# Same inputs as the stock gsplat baseline (recon/original/gs3d_input: 960x540 frames + metric sparse/0).
# Recipe: cubic B-spline exposure trajectory, 10 virtual views, 30k steps, native 960x540, all frames trained,
# classic rasterization, no coarse-to-fine. Runs in pytorch/pytorch:2.1.2-cuda11.8-cudnn8-devel (Python 3.10).
# Usage: bash run_bad_gaussians.sh <group> <pass>       (D, B, C come from the job)
set -euo pipefail
G=$1
P=$2
D=${D:-/data/sharp_meshes/heldout_20261202}
B=${B:-$D/bad_20261205}
C=${C:-$B/code}
R=$D/$G/$P/recon/original
W=$B/$G/$P
E=/opt/badgs
export TORCH_EXTENSIONS_DIR=/opt/badgs_ext TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9+PTX" MAX_JOBS=4
mkdir -p "$W"
exec > >(tee -a "$W/run.log") 2>&1
t() { date +%s; }
T0=$(t)
echo "== $G/$P on $(hostname) $(date -Is)"
nvidia-smi -L | tee "$W/gpu.txt"
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$W/gpu_mem_mib.log" 2>/dev/null || true; sleep 10; done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

# ---- environment: a venv on the pod's local disk. A shared venv on the PVC took >30 min to write (CephFS is slow
# with ~100k small files), while a local install takes a few minutes and all pods do it in parallel. ----
# GL/OpenMP libs for opencv/open3d imports; a node's apt mirror can be unreachable, so retry and carry on.
for i in 1 2 3; do apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq git libgl1 libglib2.0-0 libgomp1 > /dev/null 2>&1 && break; sleep 20; done || true
python -m venv --system-site-packages $E
printf 'torch==2.1.2\ntorchvision==0.16.2\nnumpy<2\n' > $E/constraints.txt
$E/bin/pip install -q -c $E/constraints.txt ninja nerfstudio==1.0.3 \
  https://github.com/WU-CVGL/BAD-Gaussians/archive/refs/heads/main.zip
$E/bin/python -c 'import torch, nerfstudio, gsplat, bad_gaussians; print("badgs env ok", torch.__version__, gsplat.__version__)'
$E/bin/pip freeze > "$W/pip_freeze.txt"
export PATH=$E/bin:$PATH
T_ENV=$(t)

# ---- data: images + the metric sparse model (cameras/images/points3D only) ----
mkdir -p "$W/data/sparse/0"
ln -sfn "$R/gs3d_input/images" "$W/data/images"
for f in cameras images points3D; do ln -sfn "$(realpath "$R/gs3d_input/sparse/0/$f.bin")" "$W/data/sparse/0/$f.bin"; done
echo "frames: $(ls "$W/data/images/" | wc -l)"

# ---- train ----
NAME=${G}_${P}
CFG=$W/out/$NAME/bad-gaussians/run/config.yml
if [ ! -f "$W/out/$NAME/bad-gaussians/run/nerfstudio_models/step-000030000.ckpt" ]; then
  ns-train bad-gaussians --data "$W/data" --output-dir "$W/out" --experiment-name "$NAME" --timestamp run \
    --vis tensorboard --machine.num-devices 1 \
    --steps-per-eval-batch 1000000 --steps-per-eval-image 1000000 --steps-per-eval-all-images 1000000 \
    --pipeline.model.camera-optimizer.mode cubic \
    --pipeline.model.camera-optimizer.num_virtual_views 10 \
    --pipeline.model.rasterize-mode classic \
    colmap --colmap-path sparse/0 --images-path images --downscale-factor 1 --eval-mode all --load-3D-points True
fi
T_TRAIN=$(t)

# ---- export + metric frame ----
ns-export gaussian-splat --load-config "$CFG" --output-dir "$W/export"
python "$C/pilot/bad_gaussians_to_metric.py" "$CFG" "$W/export/splat.ply" "$W/data/sparse/0" "$W/metric"
T_EXPORT=$(t)

PEAK=$(sort -n "$W/gpu_mem_mib.log" 2>/dev/null | tail -1 || echo NA)
cat > "$W/timing.json" <<EOF
{"setup_seconds": $((T_ENV - T0)), "train_seconds": $((T_TRAIN - T_ENV)), "export_seconds": $((T_EXPORT - T_TRAIN)),
 "peak_gpu_mem_mib": "${PEAK}", "gpu": "$(head -1 "$W/gpu.txt")", "input": "$R/gs3d_input",
 "recipe": "bad-gaussians cubic, 10 virtual views, 30k steps, 960x540, eval-mode all, classic rasterization"}
EOF
cat "$W/timing.json"
touch "$W/TRAINED"
echo DONE
