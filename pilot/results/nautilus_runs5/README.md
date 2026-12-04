# 2DGS on board-masked object scenes (Nautilus, 2026-11-20)

Same scenes, poses, split and mesh settings as `../nautilus_runs3` (2 mm voxels, 1 cm band, 1 m cutoff), but every training image keeps only the surfaces within 25 cm of the board center; the rest is black, and the mask is in the alpha channel so 2DGS also drops background depth when fusing. Masks: `pilot/make_region_masks.py`, made by rendering the **OpenMVS mesh** from each camera. That is the DTU protocol (masks from reference geometry), so these runs are not independent of OpenMVS.

| Mesh | Can Ø × height (mm) | Can wall RMS | Can board RMS | Box d × w × h (mm) | Box board RMS |
|---|---|---|---|---|---|
| OpenMVS | 88.6 × 112.1 | 0.34 | 0.87 | 39.6 × 93.8 × 187.9 | 2.44 |
| 2DGS far-bg, unmasked (`../nautilus_runs3/*_unbounded`) | 71.4 × 164.7 | 12.57 | 8.67 | 52.3 × 57.9 × 211.8 | 8.55 |
| 2DGS masked, DTU settings (`2dgs_*_masked`) | 77.9 × 122.9 | 8.26 | 8.12 | 59.7 × 61.9 × 133.4 (box collapsed) | 9.08 |
| 2DGS masked, far-bg settings (`2dgs_*_masked_d0`) | 67.4 × 114.6 | 11.3 | 8.28 | 28.1 × 59.7 × 226.8 | 7.88 |
| 3DGS, all Gaussians (`../nautilus_runs3/3dgs_*`) | 87.4 × 115.7 | 1.16 | 3.85 | 60.4 × 51.2 × 179.0 | 4.52 |

Box measured at 38 × 93 × 188 mm. Held-out PSNR (masked images, so not comparable with the unmasked runs): can 21.8 / 23.6 dB, box 30.7 / 33.7 dB (DTU / far-bg).

- Masking removes the far-background sheets: the can now stands on a clean board (Ø 78 × 123 mm with DTU settings, vs. 71 × 165 unmasked), but its wall is still rough (8 mm RMS) and it is still 10 mm too narrow. 3DGS remains closer.
- The box still fails: with DTU settings it collapses into a tilted slab; with far-bg settings it is a thin (28 mm) column 40 mm too tall.
- The board error is mostly an offset, not noise: the 2DGS board sits 6–7 mm below the true plane on the can scene (3–5 mm on the box), with about 5 mm RMS of bumps on top; OpenMVS sits 0.7 mm below with 0.5 mm of bumps.
- Figure: `../object_meshes_2dgs_masked.png` (same view as `../object_meshes_backends.png`). Slide 11 now uses `../object_meshes_backends_masked.png`: the backends figure with its 2DGS column replaced by the masked meshes (DTU settings for the can, far-bg settings for the box).
- Four runs, ~13–20 min each including meshing; the pod was deleted afterwards.
