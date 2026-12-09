#!/usr/bin/env bash
# Fuse a metric BAD-Gaussians model (pilot/bad_gaussians_to_metric.py output) into TSDF meshes with exactly the
# stock-gsplat settings (pilot/colab/fuse_gsplat_depth.py: train views, 2 mm / 1 cm / 1 m), then score both meshes
# with pilot/score_objects.py against the scene layout. Runs in pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel with
# envs/gs (gsplat 1.5.3, open3d) for fusion and envs/splat2 (pycolmap, trimesh, cv2) for scoring.
# Usage: bash mesh_score_bad.sh <group> <pass> [mesh|score|all]   (mesh needs a GPU; score is CPU only, so it runs
# in a separate CPU job and the GPU pods stay busy, which Nautilus's utilization check requires)
set -euo pipefail
G=$1
P=$2
STEP=${3:-all}
D=${D:-/data/sharp_meshes/heldout_20261202}
B=${B:-$D/bad_20261205}
C=${C:-$B/code}
W=$B/$G/$P
LAYOUT=$B/inputs/layout_scene${G#group}.json
exec > >(tee -a "$W/mesh_score.log") 2>&1
echo "== mesh+score $G/$P on $(hostname) $(date -Is)"
test -f "$W/TRAINED" || { echo "not trained yet: $W" >&2; exit 1; }
# GL/OpenMP libs for opencv/open3d imports; a node's apt mirror can be unreachable, so retry and carry on.
for i in 1 2 3; do apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq libgl1 libglib2.0-0 libgomp1 > /dev/null 2>&1 && break; sleep 20; done || true
s=$(date +%s)
[ "$STEP" = score ] || (
  source $D/envs/gs/bin/activate
  export GSPLAT_WHL=jit TORCH_EXTENSIONS_DIR=$D/envs/torch_ext TORCH_CUDA_ARCH_LIST='7.0;7.5;8.0;8.6;8.9+PTX' MAX_JOBS=3
  test -f "$W/mesh/fusion.json" || python "$C/pilot/colab/fuse_gsplat_depth.py" --data_dir "$D/$G/$P/recon/original/gs3d_input" \
    --ckpt "$W/metric/ckpt_metric.pt" --gsplat_examples "$D/envs/gsplat_src/examples" --out "$W/mesh" --normalize 0 \
    --voxel 0.002 --sdf_trunc 0.01 --depth_trunc 1.0
)
m=$(date +%s)
[ "$STEP" = mesh ] && { echo "{\"mesh_seconds\": $((m - s))}" > "$W/mesh_timing.json"; touch "$W/MESHED"; echo DONE; exit 0; }
test -f "$W/mesh/fusion.json" || { echo "not meshed yet: $W" >&2; exit 1; }
cd "$C/pilot"
for k in tsdf:fuse_post tsdf_opaque:fuse_opaque_post; do
  out=$W/score_${k%%:*}
  test -f "$out/score_objects.json" && continue
  tmp=$out.partial.$(date +%s)  # a fresh folder per attempt; score_objects.py refuses to overwrite
  $D/envs/splat2/bin/python -u score_objects.py "$W/mesh/${k##*:}.ply" "$D/$G/$P/metric/scale.json" "$D/$G/$P/metric/sparse/0" \
    "$LAYOUT" "$tmp" > "$W/score_${k%%:*}.log" 2>&1 && mv "$tmp" "$out" || { tail -20 "$W/score_${k%%:*}.log"; exit 1; }
  tail -3 "$W/score_${k%%:*}.log"
done
echo "{\"score_seconds\": $(( $(date +%s) - m ))}" > "$W/score_timing.json"
touch "$W/SCORED"
echo DONE
