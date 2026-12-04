#!/usr/bin/env bash
# Mesh and score each Progresso pass in sequence; continue past failures.
cd /Users/diegowilliams/Sharp_Meshes
R=pilot/results/progresso
for role in ref dim_T05 dim_T08 dim_T17 dim_T25; do
  echo "=== $role $(date +%T)"
  if pilot/mesh_openmvs.sh "$R/$role/metric/sparse/0" "$R/$role/colmap/images" "$R/$role/openmvs"; then
    for m in scene_dense_mesh scene_dense_mesh_refine; do
      [ -f "$R/$role/openmvs/$m.ply" ] || continue
      out="$R/$role/eval_${m#scene_dense_}"
      MPLCONFIGDIR=/private/tmp/claude-501/-Users-diegowilliams-Sharp-Meshes/f27ff717-175a-40a0-9c6e-203531d627e7/scratchpad/mpl \
        .venv/bin/python pilot/board_flatness.py "$R/$role/openmvs/$m.ply" "$R/$role/metric/scale.json" "$R/$role/metric/sparse/0" "$out" \
        > "$out.log" 2>&1 && echo "$role $m scored" || echo "$role $m scoring FAILED"
    done
  else
    echo "$role mesh FAILED"
  fi
done
echo "=== done $(date +%T)"
