# group2: object accuracy by pass, restoration chain and mesher

Meshes scored: 41; object rows: 164; not detected: 1.
Chamfer = symmetric unsquared, mm (lower is better); F@2 = F-score at 2 mm; dim = mean |dimension error| in mm against nominal web sizes (tuna_can 87.3, card_deck_box [66.0, 19.0, 91.0], bic_lighter refs/bic_j26_lighter.ply, tennis_ball 67.0). Averages are over the 4 objects.

## openmvs

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 |
|---|---|---|---|---|---|
| original | 1.56 / 0.78 / 1.26 | 1.47 / 0.78 / 1.47 | 1.91 / 0.73 / 1.79 | 1.48 / 0.80 / 1.84 | 1.43 / 0.80 / 1.99 |
| gopro |  | 1.42 / 0.78 / 1.48 | 1.92 / 0.72 / 1.87 |  | 1.53 / 0.80 / 1.99 |
| rltv |  | 1.50 / 0.78 / 1.48 |  |  |  |
| sidd |  | 1.43 / 0.78 / 1.51 | 1.88 / 0.73 / 1.71 |  | 1.53 / 0.79 / 1.98 |
| rltv+sidd |  |  | 1.93 / 0.72 / 1.83 |  |  |
| sidd+rltv |  |  | 1.91 / 0.73 / 1.75 |  |  |

## gs3d_tsdf

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 |
|---|---|---|---|---|---|
| original | 1.75 / 0.78 / 1.54 | 1.71 / 0.81 / 1.25 | 1.85 / 0.76 / 1.97 | 1.60 / 0.82 / 1.34 | 1.78 / 0.79 / 1.58 |
| gopro |  | 1.78 / 0.79 / 1.43 | 2.15 / 0.75 / 1.92 |  | 1.84 / 0.78 / 1.67 |
| sidd |  | 1.59 / 0.81 / 1.39 | 2.05 / 0.75 / 1.77 |  | 1.78 / 0.80 / 1.68 |
| rltv+sidd |  |  | 2.27 / 0.74 / 1.97 |  |  |
| sidd+rltv |  |  | 1.99 / 0.76 / 1.74 |  |  |

## gs3d_tsdf_opaque

Mean Chamfer (mm) / F@2 / dim error (mm):

| chain | T02 | T04 | T08 | T16 | T30 |
|---|---|---|---|---|---|
| original | 2.00 / 0.69 / 2.31 | 2.89 / 0.61 / 2.48 | 2.61 / 0.64 / 2.02 | 1.99 / 0.68 / 2.01 | 2.00 / 0.72 / 2.32 |
| gopro |  | 2.95 / 0.61 / 2.51 | 2.62 / 0.63 / 2.35 |  | 2.33 / 0.70 / 1.52 |
| sidd |  | 2.84 / 0.59 / 2.36 | 2.63 / 0.64 / 2.33 |  | 1.98 / 0.73 / 2.35 |
| rltv+sidd |  |  | 2.62 / 0.64 / 2.04 |  |  |
| sidd+rltv |  |  | 2.57 / 0.64 / 2.06 |  |  |

## Per object, mean over everything scored

| backend | object | n | Chamfer | F@2 | NC | dim error |
|---|---|---|---|---|---|---|
| openmvs | tuna_can | 14 | 1.71 | 0.73 | 0.88 | 0.58 |
| openmvs | card_deck_box | 14 | 1.17 | 0.88 | 0.94 | 2.33 |
| openmvs | bic_lighter | 14 | 2.05 | 0.63 | 0.82 | nan |
| openmvs | tennis_ball | 14 | 1.61 | 0.82 | 0.94 | 2.22 |
| gs3d_tsdf | tuna_can | 13 | 3.34 | 0.61 | 0.78 | 0.63 |
| gs3d_tsdf | card_deck_box | 13 | 1.40 | 0.74 | 0.89 | 2.80 |
| gs3d_tsdf | bic_lighter | 13 | 1.19 | 0.89 | 0.92 | nan |
| gs3d_tsdf | tennis_ball | 13 | 1.49 | 0.88 | 0.93 | 1.48 |
| gs3d_tsdf_opaque | tuna_can | 13 | 3.91 | 0.48 | 0.75 | 3.86 |
| gs3d_tsdf_opaque | card_deck_box | 13 | 1.29 | 0.82 | 0.87 | 2.16 |
| gs3d_tsdf_opaque | bic_lighter | 13 | 1.80 | 0.63 | 0.90 | nan |
| gs3d_tsdf_opaque | tennis_ball | 13 | 2.86 | 0.69 | 0.85 | 0.60 |

Reconstructed-board offset above the marker plane (mm), mean per backend: openmvs -0.25, gs3d_tsdf +6.46, gs3d_tsdf_opaque +5.73

