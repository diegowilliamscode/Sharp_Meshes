#!/usr/bin/env bash
# Train 2DGS on a metric COLMAP workspace and extract a TSDF triangle mesh in meters.
# Runs inside the surface-pod.yaml container. Usage:
#   bash run_2dgs_pod.sh <input_dir with images/ and sparse/0/> <output_run_dir>
set -euo pipefail
INPUT=$(realpath "$1")
RUN=$2
if [ -e "$RUN/model" ]; then echo "Refusing to overwrite $RUN/model" >&2; exit 1; fi
mkdir -p "$RUN"
RUN=$(realpath "$RUN")
exec > >(tee -a "$RUN/run.log") 2>&1

# Pinned to the commit vendored locally in pilot/vendor/2d-gaussian-splatting.
COMMIT=f3e3b9f
# Mesh settings in meters: 1 m depth truncation, 2 mm voxels, 1 cm SDF band.
DEPTH_TRUNC=${DEPTH_TRUNC:-1.0}
VOXEL=${VOXEL:-0.002}
SDF_TRUNC=${SDF_TRUNC:-0.01}
# 2DGS defaults are for bounded scenes (DTU: median depth, lambda_dist 100); use DEPTH_RATIO=0 LAMBDA_DIST=10 for scenes with a far background.
DEPTH_RATIO=${DEPTH_RATIO:-1.0}
LAMBDA_DIST=${LAMBDA_DIST:-100}
# EVAL=1 holds out every 8th view by name (same split as gsplat test_every=8) and scores renders.
EVAL=${EVAL:-1}
EVAL_FLAG=$([ "$EVAL" = 1 ] && echo --eval || true)

t() { date +%s; }
T0=$(t)
nvidia-smi -L | tee "$RUN/gpu.txt"
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$RUN/gpu_mem_mib.log" 2>/dev/null || true; sleep 5; done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

# ---- environment ----
export DEBIAN_FRONTEND=noninteractive
if [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then
  apt-get update -qq && apt-get install -y -qq git libgl1 libglib2.0-0 libgomp1 > /dev/null
fi
WORK=${WORK:-/workspace/2dgs}
mkdir -p "$(dirname "$WORK")"
if [ ! -d "$WORK" ]; then
  git clone -q --recursive https://github.com/hbb1/2d-gaussian-splatting.git "$WORK"
  git -C "$WORK" checkout -q "$COMMIT"
  git -C "$WORK" submodule update -q --init --recursive
fi
cd "$WORK"
# Common simple-knn build failure on newer toolchains: FLT_MAX undeclared.
grep -q '<cfloat>' submodules/simple-knn/simple_knn.cu || sed -i '1i #include <cfloat>' submodules/simple-knn/simple_knn.cu
# Newer GCC no longer pulls in <cstdint> transitively.
grep -q '<cstdint>' submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.h || sed -i '1i #include <cstdint>' submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.h
# matplotlib >= 3.10 removed FigureCanvasAgg.tostring_rgb, which 2DGS's depth colormap uses when
# tensorboard is installed (the gsplat requirements pull it in). Use buffer_rgba instead.
sed -i 's/np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)/np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()/' utils/general_utils.py
grep -q tostring_rgb utils/general_utils.py && { echo "colormap patch did not apply" >&2; exit 1; }
nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ' > "$RUN/compute_cap.txt" || true
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(cat "$RUN/compute_cap.txt" 2>/dev/null || echo 8.0)}
pip install -q open3d==0.19.0 mediapy==1.1.2 lpips==0.1.4 scikit-image tqdm trimesh plyfile opencv-python-headless ninja
{ echo "nvcc: $(nvcc --version 2>&1 | tail -1)"; echo "gcc: $(gcc --version | head -1)"; echo "CUDA_HOME=${CUDA_HOME:-unset}";
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"; } | tee "$RUN/toolchain.txt"
# Build each extension separately with full output in a log; on failure show the real compiler error.
for ext in diff-surfel-rasterization simple-knn; do
  if ! pip install -v --no-build-isolation "submodules/$ext" > "$RUN/build_$ext.log" 2>&1; then
    echo "=== build of $ext failed; errors from $RUN/build_$ext.log ===" >&2
    grep -n -i -E 'error|fatal|mismatch|not found|No such file' "$RUN/build_$ext.log" | grep -v -E 'Werror|error_|_error' | head -40 >&2
    echo "=== last 40 lines ===" >&2; tail -40 "$RUN/build_$ext.log" >&2
    exit 1
  fi
done
T_ENV=$(t)
git -C "$WORK" rev-parse HEAD > "$RUN/2dgs_commit.txt"
git -C "$WORK" submodule status > "$RUN/2dgs_submodules.txt"
pip freeze > "$RUN/pip_freeze.txt"

# ---- train (bounded-scene settings; 8-fold holdout when EVAL=1) ----
python train.py -s "$INPUT" -m "$RUN/model" -r 1 --depth_ratio "$DEPTH_RATIO" --lambda_dist "$LAMBDA_DIST" $EVAL_FLAG \
  --test_iterations 7000 30000 --save_iterations 30000 --quiet
T_TRAIN=$(t)

# ---- mesh (bounded TSDF in meters) ----
python render.py -s "$INPUT" -m "$RUN/model" $EVAL_FLAG --depth_ratio "$DEPTH_RATIO" \
  --depth_trunc "$DEPTH_TRUNC" --voxel_size "$VOXEL" --sdf_trunc "$SDF_TRUNC"
if [ "$EVAL" = 1 ]; then python metrics.py -m "$RUN/model" || echo "metrics.py failed"; fi
T_MESH=$(t)

PEAK=$(sort -n "$RUN/gpu_mem_mib.log" 2>/dev/null | tail -1 || echo NA)
cat > "$RUN/timing.json" <<EOF
{"setup_seconds": $((T_ENV - T0)), "train_seconds": $((T_TRAIN - T_ENV)), "mesh_seconds": $((T_MESH - T_TRAIN)),
 "peak_gpu_mem_mib": "${PEAK}", "eval_holdout": ${EVAL}, "depth_trunc_m": ${DEPTH_TRUNC}, "depth_ratio": ${DEPTH_RATIO}, "lambda_dist": ${LAMBDA_DIST}, "voxel_size_m": ${VOXEL}, "sdf_trunc_m": ${SDF_TRUNC},
 "input": "${INPUT}", "commit": "$(cat "$RUN/2dgs_commit.txt")"}
EOF
cat "$RUN/timing.json"
ls -la "$RUN/model/train/ours_30000/" 2>/dev/null || true
echo DONE
