# group1: object accuracy by pass, restoration chain and mesher

Meshes scored: 75; object rows: 375; not detected: 0.
Chamfer = symmetric unsquared, mm (lower is better); F@2 = F-score at 2 mm; dim = mean |dimension error| in mm against nominal web sizes (baseball 73.8, rubiks_cube [57.0, 57.0, 57.0], golf_ball 42.67, die_1 [16.0, 16.0, 16.0], die_2 [16.0, 16.0, 16.0]). Averages are over the 5 objects.

## openmvs

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 0.80 / 0.95 / 1.03 | 0.81 / 0.94 / 1.22 | 0.77 / 0.93 / 1.19 | 0.93 / 0.91 / 1.64 | 1.16 / 0.85 / 1.59 | 0.85 / 0.92 / 1.27 | 0.83 / 0.94 / 1.07 |
| bm3d |  | 0.83 / 0.94 / 1.25 | 0.77 / 0.93 / 1.18 |  | 1.03 / 0.87 / 1.41 |  | 0.83 / 0.94 / 1.08 |
| gopro |  | 0.78 / 0.94 / 1.13 | 0.82 / 0.93 / 1.18 |  | 1.10 / 0.86 / 1.51 |  | 0.85 / 0.94 / 1.06 |
| rltv |  | 0.81 / 0.94 / 1.25 | 0.78 / 0.93 / 1.15 |  | 1.00 / 0.88 / 1.44 |  | 0.82 / 0.94 / 1.07 |
| sidd |  | 0.81 / 0.94 / 1.21 | 0.78 / 0.93 / 1.16 |  | 0.93 / 0.89 / 1.40 |  | 0.84 / 0.94 / 1.05 |
| rltv+sidd |  |  | 0.77 / 0.94 / 1.13 |  |  |  |  |
| sidd+rltv |  |  | 0.77 / 0.93 / 1.11 |  |  |  |  |

## gs3d_tsdf

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 1.40 / 0.78 / 2.07 | 1.84 / 0.68 / 3.09 | 1.26 / 0.82 / 1.90 | 1.23 / 0.85 / 1.62 | 1.47 / 0.80 / 1.56 | 1.38 / 0.82 / 1.97 | 1.32 / 0.84 / 1.84 |
| bm3d |  | 2.02 / 0.64 / 3.30 | 1.28 / 0.83 / 1.95 |  | 1.50 / 0.79 / 1.82 |  | 1.28 / 0.85 / 1.71 |
| gopro |  | 2.11 / 0.60 / 3.15 | 1.44 / 0.81 / 2.13 |  | 2.00 / 0.72 / 2.21 |  | 1.30 / 0.83 / 1.69 |
| rltv |  | 2.00 / 0.63 / 3.39 | 1.21 / 0.84 / 1.89 |  | 1.50 / 0.79 / 2.06 |  | 1.30 / 0.84 / 1.70 |
| sidd |  | 1.99 / 0.62 / 3.30 | 1.21 / 0.84 / 1.79 |  | 1.55 / 0.77 / 2.09 |  | 1.34 / 0.84 / 1.66 |
| rltv+sidd |  |  | 1.18 / 0.85 / 1.76 |  |  |  |  |
| sidd+rltv |  |  | 1.27 / 0.83 / 1.87 |  |  |  |  |

## gs3d_tsdf_opaque

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 1.90 / 0.82 / 1.37 | 2.09 / 0.78 / 1.60 | 1.84 / 0.81 / 1.58 | 1.73 / 0.81 / 1.53 | 2.23 / 0.74 / 1.70 | 1.81 / 0.82 / 1.33 | 1.71 / 0.84 / 1.27 |
| bm3d |  | 2.04 / 0.76 / 1.65 | 2.04 / 0.78 / 1.69 |  | 2.07 / 0.78 / 1.47 |  | 1.82 / 0.82 / 1.29 |
| gopro |  | 2.32 / 0.75 / 1.77 | 1.98 / 0.78 / 1.82 |  | 2.22 / 0.73 / 1.43 |  | 1.91 / 0.83 / 1.23 |
| rltv |  | 2.05 / 0.79 / 1.59 | 1.82 / 0.81 / 1.66 |  | 2.09 / 0.76 / 1.69 |  | 1.78 / 0.83 / 1.20 |
| sidd |  | 1.99 / 0.79 / 1.70 | 1.78 / 0.81 / 1.59 |  | 2.04 / 0.77 / 1.44 |  | 1.84 / 0.83 / 1.20 |
| rltv+sidd |  |  | 1.69 / 0.83 / 1.53 |  |  |  |  |
| sidd+rltv |  |  | 1.86 / 0.82 / 1.62 |  |  |  |  |

## Per object, mean over everything scored

| backend | object | n | Chamfer | F@2 | NC | dim error |
|---|---|---|---|---|---|---|
| openmvs | baseball | 25 | 1.26 | 0.86 | 0.96 | 1.97 |
| openmvs | rubiks_cube | 25 | 1.28 | 0.88 | 0.95 | 2.06 |
| openmvs | golf_ball | 25 | 0.98 | 0.91 | 0.95 | 1.47 |
| openmvs | die_1 | 25 | 0.38 | 0.99 | 0.92 | 0.37 |
| openmvs | die_2 | 25 | 0.39 | 0.98 | 0.91 | 0.30 |
| gs3d_tsdf | baseball | 25 | 1.46 | 0.86 | 0.92 | 1.70 |
| gs3d_tsdf | rubiks_cube | 25 | 2.01 | 0.63 | 0.86 | 1.85 |
| gs3d_tsdf | golf_ball | 25 | 0.86 | 0.94 | 0.95 | 1.01 |
| gs3d_tsdf | die_1 | 25 | 1.52 | 0.73 | 0.78 | 3.12 |
| gs3d_tsdf | die_2 | 25 | 1.63 | 0.74 | 0.80 | 3.03 |
| gs3d_tsdf_opaque | baseball | 25 | 4.05 | 0.68 | 0.84 | 0.81 |
| gs3d_tsdf_opaque | rubiks_cube | 25 | 2.65 | 0.65 | 0.80 | 2.46 |
| gs3d_tsdf_opaque | golf_ball | 25 | 0.98 | 0.88 | 0.91 | 0.50 |
| gs3d_tsdf_opaque | die_1 | 25 | 1.02 | 0.87 | 0.80 | 1.91 |
| gs3d_tsdf_opaque | die_2 | 25 | 1.03 | 0.89 | 0.83 | 1.90 |

Reconstructed-board offset above the marker plane (mm), mean per backend: openmvs -0.13, gs3d_tsdf +6.25, gs3d_tsdf_opaque +5.08

