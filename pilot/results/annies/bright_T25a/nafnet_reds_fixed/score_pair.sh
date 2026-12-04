#!/usr/bin/env bash
set -euo pipefail
cd /data/sharp_meshes/annies_25ms_20261120_1703
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/box25-mpl
python=/tmp/box25-score/bin/python
metric=pilot/results/annies/bright_T25a/metric
until [ -f scorer-ready ]; do sleep 3; done
for variant in original reds; do
    until grep -q "^$variant mesh completed" mesh-pair.log; do sleep 4; done
    "$python" pilot/object_on_board.py "fixed/$variant/scene_dense_mesh.ply" "$metric/scale.json" "$metric/sparse/0" "fixed/$variant/eval" --shape box > "fixed/$variant/score.log" 2>&1
done
"$python" pilot/render_meshes.py --model "$metric/sparse/0" --scale-json "$metric/scale.json" --frame frame_000120.png --crop-radius 0.245 --scale 0.8 --label-px 31 --mesh 'Original frames=fixed/original/scene_dense_mesh.ply' --mesh 'NAFNet-REDS=fixed/reds/scene_dense_mesh.ply' --output mesh_pair.png > render.log
touch scored-ready
