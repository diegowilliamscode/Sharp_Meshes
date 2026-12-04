# Backends on the shake-test pilot · 2DGS and stock 3DGS vs. OpenMVS

**Result: on the original frames, OpenMVS gives the flattest board (0.77 mm RMS). 2DGS covers the whole board but sits about 2 mm behind it (2.85 mm RMS). Stock 3DGS meshed by depth fusion is unusable for metric geometry here (11.7 mm RMS, half the board missing), because its Gaussians float in front of untextured paper.** This is one pass of one scene with one run per backend.

All meshes use the same metric COLMAP poses, the same 960×540 frames and the same board-plane scoring (`pilot/board_flatness.py`, 2,000,000 samples, seed 1234). Both splatting backends hold out every 8th view and train on 55; OpenMVS uses all 63. Both splatting meshes come from a bounded TSDF in meters (2 mm voxels, 1 cm SDF band, 1 m depth cutoff, 50 largest clusters). Runs were on a Colab T4.

## Board flatness, original frames

| Backend | Board RMS (mm) | Median abs (mm) | ≤1 / ≤2 / ≤5 mm | Signed mean (mm) | Coverage | Off the ±20 mm band | Corner→mesh mean (mm) |
|---|---|---|---|---|---|---|---|
| OpenMVS (unrefined) | 0.77 | 0.50 | 81.5% / 98.7% / – | −0.32 | 100% | 0% | 0.67 |
| 2DGS | 2.85 | 1.80 | 16.1% / 58.6% / 93.1% | −1.86 | 100% | 0% | 1.72 |
| 3DGS, all Gaussians | 11.69 | 10.15 | 0.4% / 1.4% / 15.8% | +10.57 | 47% | 50% | 7.32 |
| 3DGS, opacity > 0.5 only | 10.71 | 6.82 | 7.2% / 15.1% / 39.7% | +8.60 | 48% | 49% | 4.52 |

Positive signed distance is toward the cameras. `backend_error_maps.png` shows all four maps with the same ±5 mm color limits.

- **2DGS** is smooth and complete but biased behind the board by about 2 mm, with straight-edged patches up to −4 mm and a few +5 mm spikes near the lower-right marker. OpenMVS shows neither.
- **3DGS** is accurate only on the printed markers (about 0–3 mm). Over blank paper the surface sits more than 5 mm in front of the board, or more than 20 mm and drops out of scoring, which leaves the center missing.
- **Why 3DGS fails.** Opaque Gaussian centers map back onto the SfM points (median 1.6 mm), so the meters conversion is right. At SfM points the rendered depth with every Gaussian is 0.947 of the true depth, against 0.999 with opaque Gaussians only. Translucent floaters pull the averaged depth toward the camera. Even without them, blank paper has no texture to anchor Gaussians, so it is reconstructed in front of the board.

## Held-out views (8 of 63)

| Run | PSNR | SSIM | LPIPS | Gaussians | Train time |
|---|---|---|---|---|---|
| 2DGS, original | 26.40 | 0.936 | 0.159 (VGG) | – | 39 min |
| 3DGS, original | 25.66 (26.52 at step 7k) | 0.936 | 0.114 (AlexNet) | 838k | 29 min |
| 3DGS, NAFNet-REDS frames, run 1 | 24.26 (25.64 at step 7k) | 0.896 | 0.155 (AlexNet) | 946k | 31 min |
| 3DGS, NAFNet-REDS frames, run 2 | 26.33 (26.80 at step 7k) | 0.941 | 0.096 (AlexNet) | 933k | 33 min |

The LPIPS networks differ between codebases, so LPIPS is not comparable across backends. The deblurred runs are scored against deblurred held-out frames, so their image scores are not comparable with the original runs. 3DGS image quality falls after step 7,000 in every run, a sign of overfitting to the 55 training views. Two 3DGS runs on identical inputs differ by 2.1 dB PSNR at step 30k. A single run's held-out scores are therefore not a reliable measure of a restoration effect.

## Restoration effect on 3DGS

| 3DGS mesh | Original frames | NAFNet-REDS frames (run 2) |
|---|---|---|
| All Gaussians: board RMS / coverage | 11.69 mm / 47% | 11.74 mm / 44% |
| Opacity > 0.5 only: board RMS / coverage | 10.71 mm / 48% | 10.77 mm / 47% |
| Rendered/SfM depth, all / opaque | 0.947 / 0.999 | 0.933 / 0.998 |
| Opaque Gaussian center → SfM point, median | 1.6 mm | 1.6 mm |

Floaters and the untextured paper dominate both variants, so this backend shows no effect of restoration. The first deblurred run (11.48 mm, all Gaussians only) agrees. Its fusion report is no longer kept here; its mesh is in `~/Downloads/3dgs_nafnet_reds_fixed/mesh/`.

## 2DGS on deblurred frames

The first attempt crashed at iteration 7,000. Earlier in the same Colab session, the 3DGS install had added tensorboard to the shared environment, which makes 2DGS draw depth previews with `FigureCanvasAgg.tostring_rgb`, and matplotlib 3.10 removed that call. `pilot/run_2dgs_pod.sh` now patches the call to use `buffer_rgba`. The patched function was checked locally with matplotlib 3.10.8. The rerun is pending.

## Environment

- torch 2.4.1+cu124 and Python 3.10 in a uv environment on Ubuntu 24.04 with gcc 13.3.
- The extensions were compiled with a local CUDA 12.4.1 toolkit (`toolchain.txt`), not Colab's own.
- 2DGS is at commit f3e3b9f. 3DGS uses gsplat 1.5.3 `simple_trainer default`. Scripts are in `pilot/colab/` and `pilot/run_2dgs_pod.sh`.
