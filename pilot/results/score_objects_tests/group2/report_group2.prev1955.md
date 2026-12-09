# group2: object accuracy by pass, restoration chain and mesher

Meshes scored: 76; object rows: 304; not detected: 1.
Chamfer = symmetric unsquared, mm (lower is better); F@2 = F-score at 2 mm; dim = mean |dimension error| in mm against nominal web sizes (tuna_can 87.3, card_deck_box [66.0, 19.0, 91.0], bic_lighter refs/bic_j26_lighter.ply, tennis_ball 67.0). Averages are over the 4 objects.

## openmvs

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 1.56 / 0.78 / 1.26 | 1.47 / 0.78 / 1.47 | 1.91 / 0.73 / 1.79 | 1.48 / 0.80 / 1.84 | 1.43 / 0.80 / 1.99 | 1.34 / 0.79 / 1.09 | 1.42 / 0.79 / 1.22 |
| bm3d |  | 1.42 / 0.79 / 1.45 | 1.90 / 0.73 / 1.74 |  | 1.44 / 0.81 / 1.98 |  | 1.46 / 0.80 / 1.21 |
| gopro |  | 1.42 / 0.78 / 1.48 | 1.92 / 0.72 / 1.87 |  | 1.53 / 0.80 / 1.99 |  | 1.46 / 0.80 / 1.18 |
| rltv |  | 1.50 / 0.78 / 1.48 | 1.91 / 0.73 / 1.76 |  | 1.42 / 0.81 / 1.99 |  | 1.45 / 0.79 / 1.23 |
| sidd |  | 1.43 / 0.78 / 1.51 | 1.88 / 0.73 / 1.71 |  | 1.53 / 0.79 / 1.98 |  | 1.48 / 0.79 / 1.17 |
| rltv+sidd |  |  | 1.93 / 0.72 / 1.83 |  |  |  |  |
| sidd+rltv |  |  | 1.91 / 0.73 / 1.75 |  |  |  |  |

## gs3d_tsdf

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 1.75 / 0.78 / 1.54 | 1.71 / 0.81 / 1.25 | 1.85 / 0.76 / 1.97 | 1.60 / 0.82 / 1.34 | 1.78 / 0.79 / 1.58 | 1.74 / 0.80 / 1.56 | 1.85 / 0.78 / 2.10 |
| bm3d |  | 1.77 / 0.79 / 1.63 | 2.28 / 0.73 / 1.95 |  | 1.74 / 0.79 / 1.69 |  | 1.79 / 0.79 / 1.94 |
| gopro |  | 1.78 / 0.79 / 1.43 | 2.15 / 0.75 / 1.92 |  | 1.84 / 0.78 / 1.67 |  | 1.83 / 0.78 / 2.30 |
| rltv |  | 1.66 / 0.80 / 1.44 | 2.29 / 0.74 / 1.91 |  | 1.76 / 0.79 / 1.73 |  | 1.91 / 0.78 / 2.14 |
| sidd |  | 1.59 / 0.81 / 1.39 | 2.05 / 0.75 / 1.77 |  | 1.78 / 0.80 / 1.68 |  | 1.84 / 0.79 / 2.07 |
| rltv+sidd |  |  | 2.27 / 0.74 / 1.97 |  |  |  |  |
| sidd+rltv |  |  | 1.99 / 0.76 / 1.74 |  |  |  |  |

## gs3d_tsdf_opaque

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 | ref | dim |
|---|---|---|---|---|---|---|---|
| original | 2.00 / 0.69 / 2.31 | 2.89 / 0.61 / 2.48 | 2.61 / 0.64 / 2.02 | 1.99 / 0.68 / 2.01 | 2.00 / 0.72 / 2.32 | 2.11 / 0.69 / 2.08 | 2.56 / 0.67 / 2.05 |
| bm3d |  | 2.89 / 0.61 / 2.30 | 2.63 / 0.64 / 2.39 |  | 1.94 / 0.73 / 1.54 |  | 2.61 / 0.68 / 1.90 |
| gopro |  | 2.95 / 0.61 / 2.51 | 2.62 / 0.63 / 2.35 |  | 2.33 / 0.70 / 1.52 |  | 2.68 / 0.66 / 3.43 |
| rltv |  | 2.84 / 0.62 / 2.37 | 2.60 / 0.64 / 2.42 |  | 1.95 / 0.72 / 1.36 |  | 2.66 / 0.67 / 1.95 |
| sidd |  | 2.84 / 0.59 / 2.36 | 2.63 / 0.64 / 2.33 |  | 1.98 / 0.73 / 2.35 |  | 2.64 / 0.67 / 1.79 |
| rltv+sidd |  |  | 2.62 / 0.64 / 2.04 |  |  |  |  |
| sidd+rltv |  |  | 2.57 / 0.64 / 2.06 |  |  |  |  |

## Per object, mean over everything scored

| backend | object | n | Chamfer | F@2 | NC | dim error |
|---|---|---|---|---|---|---|
| openmvs | tuna_can | 25 | 1.64 | 0.74 | 0.89 | 0.52 |
| openmvs | card_deck_box | 25 | 1.13 | 0.89 | 0.94 | 2.21 |
| openmvs | bic_lighter | 25 | 2.01 | 0.63 | 0.82 | nan |
| openmvs | tennis_ball | 25 | 1.54 | 0.83 | 0.94 | 2.06 |
| gs3d_tsdf | tuna_can | 25 | 3.31 | 0.62 | 0.78 | 0.71 |
| gs3d_tsdf | card_deck_box | 25 | 1.43 | 0.74 | 0.90 | 2.96 |
| gs3d_tsdf | bic_lighter | 25 | 1.17 | 0.89 | 0.92 | nan |
| gs3d_tsdf | tennis_ball | 25 | 1.54 | 0.87 | 0.93 | 1.57 |
| gs3d_tsdf_opaque | tuna_can | 25 | 3.91 | 0.50 | 0.76 | 3.69 |
| gs3d_tsdf_opaque | card_deck_box | 25 | 1.25 | 0.83 | 0.88 | 2.12 |
| gs3d_tsdf_opaque | bic_lighter | 25 | 1.79 | 0.64 | 0.90 | nan |
| gs3d_tsdf_opaque | tennis_ball | 25 | 2.99 | 0.67 | 0.85 | 0.70 |

Reconstructed-board offset above the marker plane (mm), mean per backend: openmvs -0.21, gs3d_tsdf +6.40, gs3d_tsdf_opaque +5.39

