# BAD-Gaussians vs. stock gsplat (TSDF meshes, original frames)

Cells are Chamfer mm / F-score at 2 mm (lower / higher is better). `best chain` is the restoration chain with the lowest stock-gsplat Chamfer for that object. Same TSDF settings (2 mm voxel, 1 cm truncation, 1 m depth, train views), same scorer and layout.

## group1

### Mesh from all Gaussians

| pass | object | stock gsplat, original | stock gsplat, best chain | BAD-Gaussians, original |
|---|---|---|---|---|
| T02 | baseball | 1.30 / 0.86 | – | – |
| T02 | rubiks_cube | 2.15 / 0.60 | – | – |
| T02 | golf_ball | 0.89 / 0.92 | – | – |
| T02 | die_1 | 1.18 / 0.80 | – | – |
| T02 | die_2 | 1.50 / 0.71 | – | – |
| T04 | baseball | 1.72 / 0.75 | 1.89 / 0.73 (sidd) | – |
| T04 | rubiks_cube | 2.49 / 0.46 | 2.20 / 0.52 (gopro) | – |
| T04 | golf_ball | 1.26 / 0.91 | 1.29 / 0.90 (rltv) | – |
| T04 | die_1 | 1.66 / 0.76 | 1.81 / 0.73 (sidd) | – |
| T04 | die_2 | 2.05 / 0.52 | 2.04 / 0.53 (bm3d) | – |
| T08 | baseball | 1.02 / 0.93 | 0.96 / 0.93 (rltv+sidd) | 1.00 / 0.90 |
| T08 | rubiks_cube | 1.64 / 0.71 | 1.59 / 0.73 (sidd) | 1.90 / 0.69 |
| T08 | golf_ball | 0.69 / 0.98 | 0.60 / 0.99 (rltv+sidd) | 1.06 / 0.84 |
| T08 | die_1 | 1.32 / 0.77 | 1.28 / 0.77 (rltv) | 1.53 / 0.73 |
| T08 | die_2 | 1.65 / 0.72 | 1.34 / 0.84 (rltv+sidd) | 1.24 / 0.80 |
| T16 | baseball | 1.26 / 0.89 | – | – |
| T16 | rubiks_cube | 1.87 / 0.66 | – | – |
| T16 | golf_ball | 0.67 / 0.99 | – | – |
| T16 | die_1 | 1.31 / 0.79 | – | – |
| T16 | die_2 | 1.03 / 0.92 | – | – |
| T30 | baseball | 0.83 / 0.95 | 0.86 / 0.95 (bm3d) | 1.06 / 0.88 |
| T30 | rubiks_cube | 2.24 / 0.65 | 2.29 / 0.62 (gopro) | 2.43 / 0.65 |
| T30 | golf_ball | 0.70 / 0.97 | 0.72 / 0.96 (bm3d) | 1.58 / 0.71 |
| T30 | die_1 | 1.38 / 0.76 | 1.56 / 0.72 (sidd) | 1.63 / 0.69 |
| T30 | die_2 | 2.19 / 0.66 | 1.57 / 0.70 (rltv) | 1.54 / 0.73 |
| dim | baseball | 1.79 / 0.84 | 1.72 / 0.83 (gopro) | – |
| dim | rubiks_cube | 1.86 / 0.63 | 1.74 / 0.70 (bm3d) | – |
| dim | golf_ball | 0.78 / 0.99 | 0.69 / 0.95 (rltv) | – |
| dim | die_1 | 1.24 / 0.78 | 1.31 / 0.77 (rltv) | – |
| dim | die_2 | 0.93 / 0.96 | 0.74 / 0.99 (gopro) | – |

### Mesh from opacity > 0.5

| pass | object | stock gsplat, original | stock gsplat, best chain | BAD-Gaussians, original |
|---|---|---|---|---|
| T02 | baseball | 4.22 / 0.69 | – | – |
| T02 | rubiks_cube | 2.84 / 0.63 | – | – |
| T02 | golf_ball | 0.97 / 0.85 | – | – |
| T02 | die_1 | 0.82 / 0.93 | – | – |
| T02 | die_2 | 0.64 / 0.99 | – | – |
| T04 | baseball | 5.20 / 0.61 | 4.79 / 0.59 (bm3d) | – |
| T04 | rubiks_cube | 2.51 / 0.61 | 2.40 / 0.62 (bm3d) | – |
| T04 | golf_ball | 1.00 / 0.86 | 0.90 / 0.86 (sidd) | – |
| T04 | die_1 | 1.01 / 0.87 | 0.91 / 0.93 (rltv) | – |
| T04 | die_2 | 0.75 / 0.93 | 0.73 / 0.98 (rltv) | – |
| T08 | baseball | 4.16 / 0.69 | 3.65 / 0.74 (rltv+sidd) | 3.39 / 0.75 |
| T08 | rubiks_cube | 2.19 / 0.69 | 1.99 / 0.72 (rltv+sidd) | 2.69 / 0.59 |
| T08 | golf_ball | 0.60 / 0.97 | 0.52 / 0.99 (rltv+sidd) | 1.18 / 0.81 |
| T08 | die_1 | 1.12 / 0.81 | 1.15 / 0.80 (rltv) | 0.90 / 0.94 |
| T08 | die_2 | 1.14 / 0.88 | 1.07 / 0.88 (rltv) | 1.06 / 0.83 |
| T16 | baseball | 3.55 / 0.68 | – | – |
| T16 | rubiks_cube | 2.64 / 0.60 | – | – |
| T16 | golf_ball | 0.63 / 0.97 | – | – |
| T16 | die_1 | 1.07 / 0.87 | – | – |
| T16 | die_2 | 0.78 / 0.96 | – | – |
| T30 | baseball | 3.97 / 0.71 | 3.38 / 0.72 (sidd) | 1.73 / 0.84 |
| T30 | rubiks_cube | 3.05 / 0.61 | 2.94 / 0.60 (gopro) | 3.20 / 0.56 |
| T30 | golf_ball | 0.95 / 0.88 | 0.82 / 0.92 (sidd) | 1.55 / 0.75 |
| T30 | die_1 | 1.10 / 0.88 | 0.99 / 0.91 (sidd) | 1.08 / 0.87 |
| T30 | die_2 | 2.08 / 0.64 | 1.12 / 0.86 (rltv) | 1.32 / 0.77 |
| dim | baseball | 3.54 / 0.73 | 3.18 / 0.73 (bm3d) | – |
| dim | rubiks_cube | 2.66 / 0.68 | 2.67 / 0.70 (rltv) | – |
| dim | golf_ball | 1.03 / 0.85 | 1.37 / 0.82 (gopro) | – |
| dim | die_1 | 0.77 / 0.95 | 0.72 / 0.96 (gopro) | – |
| dim | die_2 | 0.53 / 1.00 | 0.50 / 1.00 (sidd) | – |

### Runs

| pass | GPU | train min | Gaussians | transform check median mm | ns→metric fit max mm / deg |
|---|---|---|---|---|---|
| T02 | – | – | – | – | – |
| T04 | – | – | – | – | – |
| T08 | NVIDIA GeForce RTX 3090 | 56 | 289696 | 1.22 | 0.00 / 0.016 |
| T16 | – | – | – | – | – |
| T30 | NVIDIA RTX 5000 Ada Generation | 36 | 215115 | 1.29 | 0.00 / 0.018 |
| dim | – | – | – | – | – |

## group2

### Mesh from all Gaussians

| pass | object | stock gsplat, original | stock gsplat, best chain | BAD-Gaussians, original |
|---|---|---|---|---|
| T02 | tuna_can | 3.60 / 0.61 | – | – |
| T02 | card_deck_box | 1.41 / 0.72 | – | – |
| T02 | bic_lighter | 1.20 / 0.87 | – | – |
| T02 | tennis_ball | 0.81 / 0.92 | – | – |
| T04 | tuna_can | 3.04 / 0.64 | 2.86 / 0.67 (bm3d) | – |
| T04 | card_deck_box | 1.15 / 0.82 | 1.29 / 0.78 (sidd) | – |
| T04 | bic_lighter | 1.20 / 0.90 | 1.07 / 0.93 (bm3d) | – |
| T04 | tennis_ball | 1.45 / 0.88 | 0.92 / 0.91 (sidd) | – |
| T08 | tuna_can | 3.71 / 0.57 | detected (split from a shared cluster) (sidd+rltv) | – |
| T08 | card_deck_box | 1.45 / 0.71 | 1.43 / 0.71 (rltv+sidd) | – |
| T08 | bic_lighter | 1.11 / 0.89 | 1.11 / 0.88 (bm3d) | – |
| T08 | tennis_ball | 1.12 / 0.87 | 1.92 / 0.84 (sidd) | – |
| T16 | tuna_can | 3.04 / 0.62 | – | – |
| T16 | card_deck_box | 1.32 / 0.83 | – | – |
| T16 | bic_lighter | 1.30 / 0.89 | – | – |
| T16 | tennis_ball | 0.73 / 0.95 | – | – |
| T30 | tuna_can | 3.34 / 0.62 | 3.17 / 0.62 (gopro) | – |
| T30 | card_deck_box | 1.47 / 0.74 | 1.47 / 0.74 (sidd) | – |
| T30 | bic_lighter | 1.34 / 0.86 | 1.23 / 0.89 (gopro) | – |
| T30 | tennis_ball | 0.99 / 0.93 | 0.87 / 0.95 (bm3d) | – |
| dim | tuna_can | 3.36 / 0.66 | 3.25 / 0.68 (sidd) | – |
| dim | card_deck_box | 1.42 / 0.74 | 1.32 / 0.79 (bm3d) | – |
| dim | bic_lighter | 1.18 / 0.88 | 1.05 / 0.91 (rltv) | – |
| dim | tennis_ball | 1.42 / 0.83 | 1.37 / 0.85 (bm3d) | – |

### Mesh from opacity > 0.5

| pass | object | stock gsplat, original | stock gsplat, best chain | BAD-Gaussians, original |
|---|---|---|---|---|
| T02 | tuna_can | 3.67 / 0.55 | – | – |
| T02 | card_deck_box | 1.19 / 0.84 | – | – |
| T02 | bic_lighter | 2.01 / 0.52 | – | – |
| T02 | tennis_ball | 1.13 / 0.86 | – | – |
| T04 | tuna_can | 3.79 / 0.50 | 3.58 / 0.51 (bm3d) | – |
| T04 | card_deck_box | 1.07 / 0.89 | 1.06 / 0.90 (sidd) | – |
| T04 | bic_lighter | 1.88 / 0.58 | 1.84 / 0.64 (rltv) | – |
| T04 | tennis_ball | 4.83 / 0.46 | 4.56 / 0.48 (sidd) | – |
| T08 | tuna_can | 4.20 / 0.41 | 4.17 / 0.39 (sidd+rltv) | – |
| T08 | card_deck_box | 1.37 / 0.77 | 1.35 / 0.78 (sidd+rltv) | – |
| T08 | bic_lighter | 1.73 / 0.69 | 1.66 / 0.72 (bm3d) | – |
| T08 | tennis_ball | 3.14 / 0.67 | 2.93 / 0.71 (rltv) | – |
| T16 | tuna_can | 3.75 / 0.47 | – | – |
| T16 | card_deck_box | 1.27 / 0.85 | – | – |
| T16 | bic_lighter | 1.86 / 0.55 | – | – |
| T16 | tennis_ball | 1.07 / 0.84 | – | – |
| T30 | tuna_can | 3.82 / 0.55 | 3.44 / 0.57 (gopro) | – |
| T30 | card_deck_box | 1.39 / 0.79 | 1.39 / 0.79 (bm3d) | – |
| T30 | bic_lighter | 1.80 / 0.67 | 1.63 / 0.71 (gopro) | – |
| T30 | tennis_ball | 1.01 / 0.87 | 0.97 / 0.88 (bm3d) | – |
| dim | tuna_can | 3.97 / 0.55 | 3.87 / 0.57 (gopro) | – |
| dim | card_deck_box | 1.13 / 0.88 | 1.09 / 0.89 (rltv) | – |
| dim | bic_lighter | 1.75 / 0.65 | 1.74 / 0.69 (gopro) | – |
| dim | tennis_ball | 3.40 / 0.61 | 3.59 / 0.60 (bm3d) | – |

### Runs

| pass | GPU | train min | Gaussians | transform check median mm | ns→metric fit max mm / deg |
|---|---|---|---|---|---|
| T02 | – | – | – | – | – |
| T04 | – | – | – | – | – |
| T08 | – | – | – | – | – |
| T16 | – | – | – | – | – |
| T30 | – | – | – | – | – |
| dim | – | – | – | – | – |

