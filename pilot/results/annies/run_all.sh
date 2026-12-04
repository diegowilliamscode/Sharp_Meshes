#!/usr/bin/env bash
# Reconstruct, scale, mesh and score each Annie's pass in sequence; continue past failures.
cd /Users/diegowilliams/Sharp_Meshes
R=pilot/results/annies
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/sharp-mpl}
for role in ${ROLES:-dim_T05 dim_T08 dim_T17 bright_T25b bright_T25a}; do
  echo "=== $role $(date +%T)"
  src=$(ls -d data/raw/annies/$role/SR_*)
  if [ ! -d "$R/$role/metric" ]; then
    .venv/bin/python pilot/reconstruct_pilot.py "$src" "$R/$role/colmap" > "$R/$role.colmap.log" 2>&1 &&
    .venv/bin/python pilot/scale_reconstruction.py "$R/$role/colmap" "$R/$role/metric" --marker-side-mm 42 > "$R/$role.scale.log" 2>&1 ||
    { echo "$role reconstruction or scale FAILED"; continue; }
  fi
  pilot/mesh_openmvs.sh "$R/$role/metric/sparse/0" "$R/$role/colmap/images" "$R/$role/openmvs" || { echo "$role mesh FAILED"; continue; }
  .venv/bin/python pilot/object_on_board.py "$R/$role/openmvs/scene_dense_mesh.ply" "$R/$role/metric/scale.json" \
    "$R/$role/metric/sparse/0" "$R/$role/eval_object" --shape box > "$R/$role/eval_object.log" 2>&1 \
    && echo "$role scored" || echo "$role scoring FAILED"
done
echo "=== done $(date +%T)"
