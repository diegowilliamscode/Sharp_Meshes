# Scene 1 (group1): object accuracy by pass, restoration chain and mesher

Meshes scored: 66; object rows: 330; not detected: 0.
Chamfer = symmetric unsquared, mm (lower is better); F@2 = F-score at 2 mm; dim = mean |dimension error| in mm against nominal web sizes (baseball 73.8, rubiks_cube [57.0, 57.0, 57.0], golf_ball 42.67, die_1 [16.0, 16.0, 16.0], die_2 [16.0, 16.0, 16.0]). Averages are over the five objects.

## openmvs

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T04 | T08 | T30 | dim |
|---|---|---|---|---|
| original | 0.81 / 0.94 / 1.22 | 0.77 / 0.93 / 1.19 | 1.16 / 0.85 / 1.59 | 0.83 / 0.94 / 1.07 |
| bm3d | 0.83 / 0.94 / 1.25 | 0.77 / 0.93 / 1.18 | 1.03 / 0.87 / 1.41 | 0.83 / 0.94 / 1.08 |
| gopro | 0.78 / 0.94 / 1.13 | 0.82 / 0.93 / 1.18 | 1.10 / 0.86 / 1.51 | 0.85 / 0.94 / 1.06 |
| rltv | 0.81 / 0.94 / 1.25 | 0.78 / 0.93 / 1.15 | 1.00 / 0.88 / 1.44 | 0.82 / 0.94 / 1.07 |
| sidd | 0.81 / 0.94 / 1.21 | 0.78 / 0.93 / 1.16 | 0.93 / 0.89 / 1.40 | 0.84 / 0.94 / 1.05 |
| rltv+sidd |  | 0.77 / 0.94 / 1.13 |  |  |
| sidd+rltv |  | 0.77 / 0.93 / 1.11 |  |  |

## gs3d_tsdf

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T04 | T08 | T30 | dim |
|---|---|---|---|---|
| original | 1.84 / 0.68 / 3.09 | 1.26 / 0.82 / 1.90 | 1.47 / 0.80 / 1.56 | 1.32 / 0.84 / 1.84 |
| bm3d | 2.02 / 0.64 / 3.30 | 1.28 / 0.83 / 1.95 | 1.50 / 0.79 / 1.82 | 1.28 / 0.85 / 1.71 |
| gopro | 2.11 / 0.60 / 3.15 | 1.44 / 0.81 / 2.13 | 2.00 / 0.72 / 2.21 | 1.30 / 0.83 / 1.69 |
| rltv | 2.00 / 0.63 / 3.39 | 1.21 / 0.84 / 1.89 | 1.50 / 0.79 / 2.06 | 1.30 / 0.84 / 1.70 |
| sidd | 1.99 / 0.62 / 3.30 | 1.21 / 0.84 / 1.79 | 1.55 / 0.77 / 2.09 | 1.34 / 0.84 / 1.66 |
| rltv+sidd |  | 1.18 / 0.85 / 1.76 |  |  |
| sidd+rltv |  | 1.27 / 0.83 / 1.87 |  |  |

## gs3d_tsdf_opaque

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T04 | T08 | T30 | dim |
|---|---|---|---|---|
| original | 2.09 / 0.78 / 1.60 | 1.84 / 0.81 / 1.58 | 2.23 / 0.74 / 1.70 | 1.71 / 0.84 / 1.27 |
| bm3d | 2.04 / 0.76 / 1.65 | 2.04 / 0.78 / 1.69 | 2.07 / 0.78 / 1.47 | 1.82 / 0.82 / 1.29 |
| gopro | 2.32 / 0.75 / 1.77 | 1.98 / 0.78 / 1.82 | 2.22 / 0.73 / 1.43 | 1.91 / 0.83 / 1.23 |
| rltv | 2.05 / 0.79 / 1.59 | 1.82 / 0.81 / 1.66 | 2.09 / 0.76 / 1.69 | 1.78 / 0.83 / 1.20 |
| sidd | 1.99 / 0.79 / 1.70 | 1.78 / 0.81 / 1.59 | 2.04 / 0.77 / 1.44 | 1.84 / 0.83 / 1.20 |
| rltv+sidd |  | 1.69 / 0.83 / 1.53 |  |  |
| sidd+rltv |  | 1.86 / 0.82 / 1.62 |  |  |

## Per object, mean over everything scored

| backend | object | n | Chamfer | F@2 | NC | dim error |
|---|---|---|---|---|---|---|
| openmvs | baseball | 22 | 1.27 | 0.86 | 0.96 | 1.97 |
| openmvs | rubiks_cube | 22 | 1.28 | 0.88 | 0.95 | 2.06 |
| openmvs | golf_ball | 22 | 0.98 | 0.91 | 0.95 | 1.43 |
| openmvs | die_1 | 22 | 0.37 | 0.99 | 0.92 | 0.38 |
| openmvs | die_2 | 22 | 0.39 | 0.97 | 0.91 | 0.26 |
| gs3d_tsdf | baseball | 22 | 1.46 | 0.86 | 0.92 | 1.72 |
| gs3d_tsdf | rubiks_cube | 22 | 2.01 | 0.63 | 0.86 | 1.86 |
| gs3d_tsdf | golf_ball | 22 | 0.86 | 0.94 | 0.95 | 1.01 |
| gs3d_tsdf | die_1 | 22 | 1.56 | 0.73 | 0.77 | 3.19 |
| gs3d_tsdf | die_2 | 22 | 1.70 | 0.72 | 0.79 | 3.10 |
| gs3d_tsdf_opaque | baseball | 22 | 4.07 | 0.68 | 0.84 | 0.82 |
| gs3d_tsdf_opaque | rubiks_cube | 22 | 2.64 | 0.65 | 0.80 | 2.45 |
| gs3d_tsdf_opaque | golf_ball | 22 | 0.99 | 0.89 | 0.91 | 0.49 |
| gs3d_tsdf_opaque | die_1 | 22 | 1.04 | 0.86 | 0.80 | 1.94 |
| gs3d_tsdf_opaque | die_2 | 22 | 1.08 | 0.88 | 0.83 | 1.96 |

Reconstructed-board offset above the marker plane (mm), mean per backend: openmvs -0.12, gs3d_tsdf +6.30, gs3d_tsdf_opaque +5.12

