# Progresso can · exposure sweep · November 19, 2026

Raw sessions and capture notes: `data/raw/progresso/` (see `notes.txt` there). Each pass was reconstructed independently (end-to-end poses), scaled with ArUco markers 0–2, meshed with OpenMVS on the M1 CPU, and scored with `pilot/object_on_board.py --shape cylinder` on the unrefined `scene_dense_mesh.ply`.

| Pass | Shutter | ISO | SfM registered | Held-out 42 mm marker | Can Ø | Can height | Wall radial RMS | Board RMS, can masked | Board within 2 mm | Board coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | 5.0 ms | 454–871 | 79/79 | 42.11 mm | 88.6 mm | 112.1 mm | 0.34 mm | 0.87 mm | 97.2% | 73% |
| dim_T05 | 5.0 ms | 5181 (max) | 85/85 | 42.37 mm | 87.5 mm | 112.5 mm | 0.59 mm | 1.51 mm | 82.1% | 97% |
| dim_T08 | 8.3 ms | 6216 (max) | 76/76 | 42.31 mm | 87.7 mm | 112.2 mm | 0.30 mm | 1.29 mm | 87.3% | 100% |
| dim_T17 | 16.7 ms | 5659–6216 | 70/70 | 42.19 mm | 88.0 mm | 113.0 mm | 0.33 mm | 1.35 mm | 89.6% | 96% |
| dim_T25 | 25.0 ms | 3743–4646 | 60/60 | 42.28 mm | 87.7 mm | 130.3 mm | 0.49 mm (p95 20 mm) | 6.33 mm | 59.8% | 50% |

Notes
- Can dimensions are internal consistency only until caliper measurements are recorded.
- The 25 ms mesh carries stray surfaces above the can and the board; they raise the measured height and enlarge the masked footprint (41% of the board), so its board score covers half the board.
- The reference mesh is missing one corner of the board (73% coverage outside the footprint).
- One pass per shutter time, so differences of a few tenths of a millimetre between the 5–16.7 ms passes are not established.
- `board_flatness.py` outputs (`eval_mesh*`) include the can wall and are not valid for objects standing on the board; use `eval_object/`.

Reproduce: `bash pilot/results/progresso/mesh_all.sh` (expects the `colmap/` and `metric/` folders made by `pilot/reconstruct_pilot.py` and `pilot/scale_reconstruction.py --marker-side-mm 42`), then `pilot/object_on_board.py <mesh> <scale.json> <metric sparse/0> <out> --shape cylinder`.
