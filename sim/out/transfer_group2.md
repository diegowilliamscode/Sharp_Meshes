# Grasp transfer, scene 2 (25 OpenMVS meshes, 100 object grasps)

Grasp planned on the reconstruction, executed on the true object (exact shape at the consensus pose). Control: planned on the true object. Min force = lowest grip force per finger (N) that lifts 10 cm and holds 2 s; μ×1 = estimated friction, μ×0.5 = half of it. Nominal = 10 N, μ×1. Neighbour moved: largest displacement of any other object during the nominal grasp.

## Per object

| object | transfer success (nominal) | control success | min force recon-plan μ×1 / μ×0.5 (median) | control μ×1 / μ×0.5 | median width error mm | median centre offset mm | worst width error mm | neighbour moved > 10 mm (recon plan / control) |
|---|---|---|---|---|---|---|---|---|
| bic_lighter | 22/25 | 25/25 | 0.25 / 0.50 | 0.25 / 0.50 | +1.5 | 1.2 | +4.2 | 0 / 0 |
| card_deck_box | 25/25 | 25/25 | 1.00 / 2.00 | 1.00 / 2.00 | +2.5 | 1.4 | +3.9 | 0 / 0 |
| tennis_ball | 19/25 | 25/25 | 0.50 / 1.00 | 0.50 / 1.00 | +0.5 | 1.3 | +3.5 | 5 / 0 |
| tuna_can | 19/25 | 25/25 | 1.50 / 3.00 | 1.50 / 3.00 | +3.5 | 1.3 | +4.7 | 12 / 5 |

## Per mesh: min grip force when planned on the reconstruction, μ×0.5 (control in brackets)

| pass | chain | bic_lighter | card_deck_box | tennis_ball | tuna_can |
|---|---|---|---|---|---|
| T02 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | bm3d | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | gopro | 0.5 (0.5) | 2 (2) | not segmented | not segmented |
| T04 | rltv | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | sidd | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | bm3d | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | gopro | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | rltv | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | sidd | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | rltv+sidd | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T08 | sidd+rltv | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T16 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T30 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T30 | bm3d | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T30 | gopro | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T30 | rltv | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T30 | sidd | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| dim_8ms_1600 | original | not segmented | 2 (2) | not segmented | not segmented |
| dim_8ms_1600 | bm3d | 0.5 (0.5) | 2 (2) | not segmented | not segmented |
| dim_8ms_1600 | gopro | not segmented | 2 (2) | not segmented | not segmented |
| dim_8ms_1600 | rltv | 0.5 (0.5) | 2 (2) | not segmented | not segmented |
| dim_8ms_1600 | sidd | not segmented | 2 (2) | not segmented | not segmented |
| 4ms_400_long | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |

## Grasps that fail on the true object (15)

| pass | chain | object | fails at | width error mm | centre along / across mm | top error mm | closing yaw vs control ° | succeeds on its own reconstruction |
|---|---|---|---|---|---|---|---|---|
| T04 | gopro | tennis_ball | nominal | – | – / – | – | – | None |
| T04 | gopro | tuna_can | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | original | bic_lighter | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | original | tennis_ball | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | original | tuna_can | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | bm3d | tennis_ball | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | bm3d | tuna_can | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | gopro | bic_lighter | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | gopro | tennis_ball | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | gopro | tuna_can | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | rltv | tennis_ball | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | rltv | tuna_can | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | sidd | bic_lighter | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | sidd | tennis_ball | nominal | – | – / – | – | – | None |
| dim_8ms_1600 | sidd | tuna_can | nominal | – | – / – | – | – | None |
