# OpenMVS mesh · original frames · November 18, 2026

The first triangle mesh of the shake-test pilot, built on the M1 Mac (CPU only). 2DGS needs CUDA, and Nautilus is currently refusing new pods for this account because of low past utilization, so OpenMVS is the local surface backend. The 2DGS run is staged separately in `pilot/run_2dgs_pod.sh` and `pilot/results/2dgs_input_SR_2026-11-18_15-06-00.tar.gz`.

## Inputs

- Metric COLMAP model `../metric/sparse/0`: 63/63 registered views, 6,453 points, scaled with markers 0–2 at 0.0668011 m per SfM unit.
- Images `../colmap/images`: every tenth frame of `wide.mp4`, downsampled to 960 × 540. Shared PINHOLE camera with no distortion terms; the frames are used as is.
- OpenMVS 2.4.0 (conda-forge `osx-arm64`, CPU build) in conda env `openmvs`.

## Pipeline and timing (Apple M1, 8 GB, 6 threads)

| Step | Command | Time | Output |
|---|---|---|---|
| Import | `InterfaceCOLMAP` | <1 s | `scene.mvs` |
| Densify | `DensifyPointCloud --resolution-level 0` | 57 s | `scene_dense.ply`, 418,935 points |
| Mesh | `ReconstructMesh` | 12 s | `scene_dense_mesh.ply`, 127,494 vertices / 254,869 faces |
| Refine | `RefineMesh --resolution-level 0` | 207 s | `scene_dense_mesh_refine.ply`, 21,538 vertices / 42,776 faces |

Coordinates are in meters, in the original COLMAP world frame. Depth maps were deleted after meshing to save disk space; densify regenerates them in about a minute. To repeat into a new folder:

```sh
pilot/mesh_openmvs.sh pilot/results/SR_2026-11-18_15-06-00/metric/sparse/0 pilot/results/SR_2026-11-18_15-06-00/colmap/images pilot/results/SR_2026-11-18_15-06-00/openmvs-repeat
```

## Board flatness check

The printed scale board is the only physical reference in this capture. `pilot/board_flatness.py` fits a plane to the 16 triangulated marker corners, then scores 2,000,000 area-weighted surface samples (seed 1234) that lie inside the corner hull (310 cm²) and within 20 mm of the plane. A synthetic plane offset by 1 mm scored +1.000 mm in a self-test.

| Mesh | RMS (mm) | Median abs (mm) | 95th pct abs (mm) | Within 1 / 2 / 5 mm | Signed mean (mm) | Coverage (2 mm cells) | Corner→mesh mean / max (mm) |
|---|---|---|---|---|---|---|---|
| `scene_dense_mesh.ply` | 0.77 | 0.50 | 1.49 | 81.5% / 98.7% / 100% | −0.32 | 100% | 0.67 / 1.87 |
| `scene_dense_mesh_refine.ply` | 0.67 | 0.50 | 1.28 | 88.0% / 99.9% / 100% | −0.33 | 100% | 0.55 / 1.11 |

Error maps use identical ±5 mm color limits: `eval_mesh/board_error_map.png`, `eval_mesh_refine/board_error_map.png`. Full numbers are in each folder's `board_flatness.json`.

```sh
.venv/bin/python pilot/board_flatness.py <mesh.ply> pilot/results/SR_2026-11-18_15-06-00/metric/scale.json pilot/results/SR_2026-11-18_15-06-00/metric/sparse/0 <output dir>
```

## Limitations

- The reference plane comes from corners triangulated with the same camera poses, so this checks surface consistency against a known-flat target in the same frame, not absolute accuracy. The corners themselves fit a plane to 0.38 mm RMS, which sets the floor on how small these residuals can meaningfully get.
- The score assumes the printed sheet was flat. Paper curl or tape bumps would read as mesh error.
- The board is textured, and the errors are only a few times the reconstruction noise. Results here do not transfer to the laptop's glossy screen or repeated keyboard texture. No CAD-backed object exists in this capture.
- Exposure was automatic (5.007 ms fixed, ISO 205–646), so this mesh is the "original" baseline only. No restored frame set has been reconstructed yet.
