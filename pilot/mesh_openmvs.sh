#!/usr/bin/env bash
# CPU OpenMVS mesh from a metric (scaled) undistorted PINHOLE COLMAP model.
# Usage: pilot/mesh_openmvs.sh <metric sparse/0 dir> <images dir> <output dir>
# Produces scene_dense.ply, scene_dense_mesh.ply, scene_dense_mesh_refine.ply, timing.txt.
# Depth maps (*.dmap, ~0.8 GB for 63 views at 960x540) are deleted after meshing; densify regenerates them in ~1 min.
set -euo pipefail
MODEL=$(realpath "$1"); IMAGES=$(realpath "$2"); OUT=$3
B=${OPENMVS_BIN:-/opt/homebrew/Caskroom/miniforge/base/envs/openmvs/bin}
PY=${PY:-$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python}
THREADS=${THREADS:-6}
if [ -e "$OUT" ]; then echo "Refusing to overwrite $OUT" >&2; exit 1; fi
mkdir -p "$OUT/colmap_text/sparse"
ln -s "$IMAGES" "$OUT/colmap_text/images"
"$PY" -I -c "import pycolmap,sys; pycolmap.Reconstruction(sys.argv[1]).write_text(sys.argv[2])" "$MODEL" "$OUT/colmap_text/sparse"
cd "$OUT"
step() { local name=$1; shift; local s; s=$(date +%s); "$@" > "$name.out" 2>&1 || { echo "$name failed; see $OUT/$name.out" >&2; exit 1; }; echo "$name $(( $(date +%s) - s ))s" | tee -a timing.txt; }
step import  "$B/InterfaceCOLMAP" -w . -i colmap_text -o scene.mvs
step densify "$B/DensifyPointCloud" -w . -i scene.mvs -o scene_dense.mvs --resolution-level 0 --max-threads "$THREADS"
step mesh    "$B/ReconstructMesh" -w . -i scene_dense.mvs -o scene_dense_mesh.mvs --max-threads "$THREADS"
step refine  "$B/RefineMesh" -w . -i scene_dense.mvs -m scene_dense_mesh.ply -o scene_dense_mesh_refine.mvs --resolution-level 0 --max-threads "$THREADS"
rm -f depth*.dmap
ls -la *.ply
