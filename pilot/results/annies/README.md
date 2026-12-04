# Annie's box · November 19, 2026

Raw sessions and capture notes are in `data/raw/annies/notes.txt`. Each original pass was reconstructed independently, scaled with ArUco markers 0–2, meshed with OpenMVS on the M1 (`run_all.sh`, Metal depth estimation), and scored with `pilot/object_on_board.py --shape box` on the unrefined `scene_dense_mesh.ply`. Box extents follow the middle of each reconstructed wall. Height is the median of the top surface.

| Pass | Shutter | Light | SfM registered | Held-out 42 mm marker | Mesh depth × width × height | Error vs. 38 × 93 × 188 mm | Wall RMS | Board RMS, box masked | Board coverage |
|---|---|---|---|---|---|---|---|---|---|
| dim_T05 | 5.0 ms | dim | 74/75 | 41.96 mm | 39.6 × 93.8 × 187.9 | +1.6 / +0.8 / −0.1 | 1.51 mm | 2.44 mm | 100% |
| dim_T08 | 8.3 ms | dim | 71/71 | 42.16 mm | 38.8 × 92.9 × 191.6 | +0.8 / −0.1 / +3.6 | 1.53 mm | 1.62 mm | 9% |
| dim_T17 | 16.7 ms | dim | 70/70 | 42.01 mm | 38.0 × 94.0 × 190.7 | 0.0 / +1.0 / +2.7 | 1.70 mm | 1.53 mm | 91% |
| bright_T25b | 16.7–25 ms | bright | 108/109 | 41.94 mm | 39.7 × 94.8 × 192.3 | +1.7 / +1.8 / +4.3 | 1.58 mm | 1.28 mm | 100% |
| bright_T25a | 25 ms | bright | 82/83 | 41.54 mm | 40.1 × 94.9 × 193.8 | +2.1 / +1.9 / +5.8 | 1.75 mm | 0.95 mm | 40% |

Notes
- Reference dimensions are the user's re-measurement, 38 × 93 × 188 mm (the first reading, 32 × 88 × 181 mm, was wrong). The box is not uniform, so the reference itself is uncertain by about ±1 mm per dimension.
- Height error grows with blur: about 0–4 mm in the dim 5–16.7 ms passes, 4–6 mm in the blurry 25 ms bright passes.
- The fit recovers a synthetic 32 × 88 × 181 mm box exactly at arbitrary rotation.
- Board coverage below 50% means the masked footprint or missing board surface left little to score; those board RMS values cover a small area.
- There is no sharp 5 ms bright reference and no 30 ms dim pass for this object.

The [25 ms fixed-pose deblurring experiment](bright_T25a/nafnet_reds_fixed/README.md) compares NAFNet-REDS with a matched original run on Nautilus.
