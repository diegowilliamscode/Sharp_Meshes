#!/usr/bin/env bash
set -euo pipefail
root=/data/sharp_meshes/annies_25ms_20261120_1703
cd "$root"
original="$root/pilot/results/annies/bright_T25a"
export PATH="/tmp/box25-cuda/bin:$PATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for variant in original reds; do
    input="$original/colmap/images"
    if [ "$variant" = reds ]; then
        input="$root/restored_png/images"
        until [ -s "$root/restored_png/restoration.json" ]; do sleep 5; done
    fi
    out="$root/repeat/$variant"
    mkdir -p "$out/colmap_text"
    ln -s "$original/openmvs/colmap_text/sparse" "$out/colmap_text/sparse"
    ln -s "$input" "$out/colmap_text/images"
    cd "$out"
    InterfaceCOLMAP -w . -i colmap_text -o scene.mvs > import.log 2>&1
    DensifyPointCloud -w . -i scene.mvs -o scene_dense.mvs --resolution-level 0 --max-threads 3 > densify.log 2>&1
    ReconstructMesh -w . -i scene_dense.mvs -o scene_dense_mesh.mvs --max-threads 3 > mesh.log 2>&1
    test -s scene_dense_mesh.ply
    echo "$variant mesh completed"
done
