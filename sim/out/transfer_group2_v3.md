# Grasp transfer, scene 2 (25 OpenMVS meshes, 100 object grasps)

Grasp planned on the reconstruction, executed on the true object (exact shape at the consensus pose). Control: planned on the true object. Min force = lowest grip force per finger (N) that lifts 10 cm and holds 2 s; μ×1 = estimated friction, μ×0.5 = half of it. Nominal = 10 N, μ×1. Neighbour moved: largest displacement of any other object during the nominal grasp.

## Per object

| object | transfer success (nominal) | control success | min force recon-plan μ×1 / μ×0.5 (median) | control μ×1 / μ×0.5 | median width error mm | median centre offset mm | worst width error mm | neighbour moved > 10 mm (recon plan / control) |
|---|---|---|---|---|---|---|---|---|
| bic_lighter | 25/25 | 25/25 | 0.25 / 0.50 | 0.25 / 0.50 | +1.5 | 1.3 | +4.2 | 0 / 0 |
| card_deck_box | 25/25 | 25/25 | 1.00 / 2.00 | 1.00 / 2.00 | +2.6 | 1.4 | +3.8 | 0 / 0 |
| tennis_ball | 25/25 | 25/25 | 0.50 / 1.00 | 0.50 / 1.00 | +2.8 | 0.9 | +4.7 | 4 / 0 |
| tuna_can | 25/25 | 25/25 | 1.50 / 3.00 | 1.50 / 3.00 | +3.6 | 1.8 | +4.8 | 0 / 0 |

## Per mesh: min grip force when planned on the reconstruction, μ×0.5 (control in brackets)

| pass | chain | bic_lighter | card_deck_box | tennis_ball | tuna_can |
|---|---|---|---|---|---|
| T02 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | bm3d | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| T04 | gopro | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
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
| dim_8ms_1600 | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| dim_8ms_1600 | bm3d | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| dim_8ms_1600 | gopro | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| dim_8ms_1600 | rltv | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| dim_8ms_1600 | sidd | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |
| 4ms_400_long | original | 0.5 (0.5) | 2 (2) | 1 (1) | 3 (3) |

## Grasps that fail on the true object (0)

None: every grasp planned on a reconstruction lifted its true object, at both friction levels.
