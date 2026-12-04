# Original vs. deblurred · shake-test pilot · November 18, 2026

**Result: pretrained NAFNet-REDS deblurring made the frames visibly sharper and the reconstructed board surface worse.** Board-plane RMS rose from 0.77 mm to 1.02 mm with the camera poses held fixed, and to 0.97 mm with poses re-estimated. A repeat of the original pipeline varied by 0.07 mm. This is one pass of one scene with a single repeat, so treat it as a pilot observation, not an established effect.

## What was compared

All four runs use the same 63 frames (every tenth frame of `wide.mp4`, 1920×1080, 5.007 ms shutter, auto ISO 205–646), the same COLMAP settings, the same OpenMVS 2.4.0 CPU mesh pipeline (`pilot/mesh_openmvs.sh`), and the same board-plane scoring (`pilot/board_flatness.py`, 2,000,000 surface samples, seed 1234).

| Run | Frames | Poses | Folder |
|---|---|---|---|
| Original | original | COLMAP on original frames, marker-scaled | `../openmvs/` |
| Original repeat | original | COLMAP rerun on the same frames, marker-scaled again | `../variants/original_repeat/` |
| NAFNet-REDS, fixed poses | deblurred | original metric poses reused unchanged | `../variants/nafnet_reds/fixed_pose/` |
| NAFNet-REDS, re-estimated poses | deblurred | COLMAP on deblurred frames, marker-scaled | `../variants/nafnet_reds/end_to_end/` |

The fixed-pose run isolates the effect of changed pixels on surface reconstruction. The re-estimated run includes the effect on pose recovery as well. The repeat estimates how much the pipeline varies by itself: COLMAP with four threads is not bit-for-bit repeatable despite a fixed seed (6,434 vs. 6,453 points).

## Results (unrefined OpenMVS meshes)

| Variant | Registered | Points | Reproj (px) | Withheld marker (mm) | Board RMS (mm) | Median abs (mm) | ≤1 / ≤2 mm | Signed mean (mm) | Coverage | Corner→mesh mean (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| Original | 63/63 | 6,453 | 0.585 | 42.03 | 0.77 | 0.50 | 81.5% / 98.7% | −0.32 | 100% | 0.67 |
| Original repeat | 63/63 | 6,434 | 0.589 | 42.05 | 0.70 | 0.46 | 85.7% / 99.1% | −0.13 | 100% | 0.57 |
| NAFNet-REDS, fixed poses | 63/63 | 6,453* | 0.585* | 42.03* | 1.02 | 0.68 | 67.7% / 94.2% | −0.49 | 100% | 0.66 |
| NAFNet-REDS, re-estimated poses | 63/63 | 5,350 | 0.576 | 41.99 | 0.97 | 0.61 | 73.0% / 95.4% | −0.40 | 100% | 0.60 |

\* Inherited from the original model, since these poses were not re-estimated.

Refined meshes (`RefineMesh`, about 21k vertices each) keep the same order: original 0.67 mm, repeat 0.63 mm, fixed-pose deblurred 0.88 mm, re-estimated deblurred 0.82 mm RMS. Each run's `eval_refine/` folder has the details.

## Figures

- `board_error_maps.png` shows all four board error maps with identical ±5 mm limits. The deblurred meshes show localized ±2–3 mm blobs that the original and repeat do not.
- `restoration_crops.png` shows frame 590, the fastest-moving selected frame (1.26 rad/s, 5.01 ms, ISO 524), at a board marker, keyboard legends, and a printed label. Original is on the left and NAFNet-REDS on the right. The label and marker edges are clearly sharper after deblurring.

## Restoration details

- **Checkpoint:** NAFNet-REDS-width64, pretrained and frozen (SHA-256 `175fe8b3…`). The plan named NAFNet-GoPro; that checkpoint diverged on tiles dominated by the dark laptop screen, with bottleneck activations up to about 420,000 and outputs around ±2,300 instead of 0–1. The divergence was identical on CPU and in the authors' full-frame TLC configuration, while the same loaded model was stable on the repository demo image. REDS was stable on every tile.
- **Inference:** plain NAFNet on 384×384 tiles with 64 px overlap and linear feathering, on the M1 GPU (MPS). GPU output matched CPU to within 1×10⁻⁴ of one gray level on checked tiles. Restoration ran at 1920×1080, then was downsampled with the same INTER_AREA 0.5× resize as the original frames.
- **Divergence check:** 0 of 1,512 tiles had raw output outside [−0.5, 1.5]. Mean absolute change per frame was 1.7–2.8 / 255, median 2.0. Total time was 1,387 s, median 21 s per frame.
- Details are in `../variants/nafnet_reds/restoration.json`, and the code is `pilot/deblur_nafnet.py`.

## Why BM3D was not run

Flat regions of the pilot frames vary by about 0.5 / 255 even at ISO 646, after the estimator correction in `pilot/restore_bm3d.py`. The iPhone's processing and H.264 compression have already removed visible noise, so this pass cannot test denoising. That needs the planned dim pass.

## Limitations

- **One pass, one scene, one repeat.** A single repeat gives a rough sense of pipeline variation, not a confidence interval. More repeats, or bootstrapping over frames, would firm it up.
- **The reference is a printed sheet, not CAD.** The plane comes from triangulated marker corners, which are flat to 0.38–0.41 mm RMS. In the re-estimated run, the reference is re-triangulated from that run's own poses. Paper curl would read as error equally in all runs.
- **Backend:** OpenMVS multi-view stereo, not 2DGS. Photo-consistency stereo may be especially sensitive to view-inconsistent sharpening. Whether 2DGS reacts the same way is open.
- **Mechanism not established.** The working hypothesis is that per-frame network sharpening is not consistent across views. Inspecting cross-view consistency of the restored texture, or depth-map agreement per view, would test it.
- The pass used automatic exposure, so it does not sample the planned shutter sweep.

## Reproduce

From the project folder:

```sh
.venv/bin/python pilot/deblur_nafnet.py data/raw/pilot/shake_test/SR_2026-11-18_15-06-00 pilot/results/SR_2026-11-18_15-06-00/colmap <new_variant_dir> --checkpoint reds
pilot/mesh_openmvs.sh pilot/results/SR_2026-11-18_15-06-00/metric/sparse/0 <new_variant_dir>/images <new_variant_dir>/fixed_pose/openmvs
.venv/bin/python pilot/board_flatness.py <new_variant_dir>/fixed_pose/openmvs/scene_dense_mesh.ply pilot/results/SR_2026-11-18_15-06-00/metric/scale.json pilot/results/SR_2026-11-18_15-06-00/metric/sparse/0 <new_variant_dir>/fixed_pose/eval
```

For re-estimated poses, run `pilot/sfm_images.py` from inside `pilot/`, then `pilot/scale_reconstruction.py --marker-side-mm 42`, then the same mesh and score steps. `pilot/compare_variants.py` rebuilds this table and both figures.
