# Object scenes: 2DGS and 3DGS vs. OpenMVS (Nautilus, 2026-11-20)

Soup can = `progresso/ref` (bright 5 ms); pasta box = `annies/dim_T05` (dim 5 ms). Same metric COLMAP poses as the OpenMVS meshes; every 8th view held out. TSDF in meters (2 mm voxels, 1 cm band, 1 m cutoff, 50 largest clusters). Scored with `pilot/object_on_board.py` (`--shape cylinder` / `--shape box`). Box measured at 38 × 93 × 188 mm; can not yet calipered.

| Mesh | Can Ø × height (mm) | Can wall RMS | Can board RMS | Box d × w × h (mm) | Box board RMS |
|---|---|---|---|---|---|
| OpenMVS | 88.6 × 112.1 | 0.34 | 0.87 | 39.6 × 93.8 × 187.9 | 2.44 |
| 2DGS, DTU settings (`../nautilus_runs/2dgs_*`) | – × 10.6 (can missing) | 7.09 | 8.35 | not detected | 9.48 |
| 2DGS, same models, expected-depth remesh (`*_remesh_d0`) | – × 10.6 | 7.15 | 8.38 | not detected | 9.58 |
| 2DGS, retrained depth_ratio 0, lambda_dist 10 (`*_unbounded`) | 71.4 × 164.7 | 12.57 | 8.67 | 52.3 × 57.9 × 211.8 | 8.55 |
| 3DGS, all Gaussians (`3dgs_*/mesh/fuse_post.ply`) | 87.4 × 115.7 | 1.16 | 3.85 | 60.4 × 51.2 × 179.0 | 4.52 |
| 3DGS, opacity > 0.5 (`fuse_opaque_post.ply`) | 81.5 × 109.6 | 3.32 | 3.12 | 45.8 × 43.8 × 178.0 | 7.46 |

Held-out PSNR: 2DGS can 19.4 / 21.3 dB (DTU / far-background settings), box 31.0 / 32.2; 3DGS can 24.9, box 35.2. One run each.

- With the default (DTU) settings 2DGS loses both objects: the can is a dent in the board. Rebuilding its mesh with expected depth changes nothing; retraining with far-background settings brings the objects back, wrapped in loose sheets that spoil the measurements.
- 3DGS gets the can's size within 4 mm but leaves floaters around it, and misses the box footprint.
- Figure: `../object_meshes_backends.png` (`pilot/render_meshes.py`, orbit −30°, tilt −10°, `--crop-radius 0.25`).
- Also here: `2dgs_laptop_nafnet_reds_fixed` (laptop, NAFNet-REDS frames, fixed poses): board RMS 1.88 mm vs. 2.85 mm for the Colab run on the original frames; different GPU and one run each. The original-frames rerun (`2dgs_laptop_original`) was cut off by the pod's 6 h limit and has no mesh.
- `failed_3dgs_git/`: the first 3DGS attempt, which stopped because the pod had no git (fixed in `pilot/colab/run_3dgs_gsplat.sh`).
