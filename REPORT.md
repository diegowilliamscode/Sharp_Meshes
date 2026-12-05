# Sharp Meshes from Shaky Cameras: final report (draft)

**ECE 253 · Diego Williams · December 5, 2026** · draft of December 4, 17:00 PST. Both scenes are fully scored. The one item still marked **[pending]** (end-to-end COLMAP on the two bright references, §6) was running at the time of writing and does not affect any result below.

## 1. Question and answer in one paragraph

At a fixed handheld orbit speed, which combination of shutter time, ISO and image restoration gives the most accurate metric mesh? We captured two held-out tabletop scenes with an iPhone 17 Pro Max at locked 1920×1080/30 fps over a brightness-matched exposure sweep (2, 4, 8, 16 and 30 ms with ISO 1600 down to 100), plus a bright reference and a dim, noise-dominant pass. We restored each degraded pass with four methods (gyro-driven RL-TV deblurring, NAFNet-GoPro, noise-calibrated BM3D, NAFNet-SIDD) and two cascades. We reconstructed every variant three ways (OpenMVS on fixed poses, 3DGS with TSDF fusion on fixed poses, and end-to-end COLMAP), then scored nine objects (five in scene 1, four in scene 2) against known geometry. **Main finding (scene 1):** with OpenMVS, restoration changed object error by at most ±0.05 mm at 4 and 8 ms and on the dim pass, a tie. It helped only at the longest shutter, 30 ms, where SIDD lowered mean Chamfer from 1.16 to 0.93 mm and RL-TV to 1.00 mm. A rerun of the same OpenMVS job scored 1.07 mm, so run-to-run variation is about 0.1 mm and only the 30 ms gains are larger than it (SIDD's margin shrinks to 0.14 mm against the rerun). **Scene 2 does not confirm the 30 ms gain:** with OpenMVS, every restorer stayed within −0.05 to +0.10 mm of the original frames on every pass, 30 ms included, all inside run-to-run variation. Its 30 ms pass carried less motion blur (median gyro-predicted blur 6.8 px against 10.1 px in scene 1), and its error is dominated by a glossy black lighter whose specular sides stereo matching cannot recover, whatever the frames. In scene 1 a 4–8 ms shutter without restoration matched or beat every restored long-shutter variant; in scene 2 shutter time made no consistent difference (1.43–1.56 mm from 2 to 30 ms, apart from one 8 ms outlier). **Answer:** on this phone, keep the shutter short and raise ISO; the phone's own processing already removes ISO 1600 noise, and restoration is at best a small, scene-dependent gain at long shutters.

## 2. Data

| Scene | Objects (known geometry) | Passes |
|---|---|---|
| Group 1 (scene A) | baseball (Ø 73.8 mm), Rubik's cube (57 mm), golf ball (Ø 42.67 mm), 2 dice (16 mm) | T02, T04, T08, T16, T30, ref 4 ms/ISO 400 slow (269 frames), dim 8 ms/ISO 1600 |
| Group 2 (scene B) | StarKist tuna can (cylinder Ø 87.3 × 33.0 mm, 307 can), Bicycle card-deck box on its short end (66 × 19 × 91 mm), BIC Maxi J26 lighter standing (82 × 25 × 15 mm), Penn tennis ball (Ø 67.0 mm) | T02, T04, T08, T16, T30, ref 4 ms/ISO 400 long (245 frames), dim 8 ms/ISO 1600 |

- **Capture.** Sensor Recorder Pro 1.6: wide 1× lens, fixed shutter and ISO, focus locked at 0.349 (Group 1) / 0.348 (Group 2), white balance locked, gyro at ~100 Hz. Video is HEVC with the encoder's motion-compensated temporal filter (MCTF) on, which cannot be disabled. The sweep is brightness-matched (shutter × ISO ≈ 3200). Achieved shutter and ISO are logged per frame (`wide_info.csv`).
- **Frames.** Every 10th frame (70–269 per pass), decoded once to lossless PNG (`pilot/decode_frames.py`). Every restorer reads the same decoded frames, and each frame's 0.5× resize is byte-checked against the COLMAP image.
- **Scale.** 42 mm ArUco board. Scale comes from markers 0–2, with marker 3 withheld as a check. In Group 2, marker 0 is often hidden behind objects (T08: 0 of 115 views), so T02, T04, T08 and the reference take scale from markers 1–2 (T16, T30 and dim use 0–2); the markers used are recorded in `scale.json`.
- **Archive.** `data/raw/<scene>/<pass>/` (unmodified exports + SHA256SUMS), mirrored on the Nautilus PVC with hashes re-verified after upload. The manifest is `pilot/heldout/dataset.json`, with capture notes in `data/raw/group{1,2}/notes.txt`. Group 1's first 8 ms run was discarded (camera too close) and replaced by run 2 before any results were seen.

## 3. Methods

- **Noise calibration** (`pilot/calibrate_noise.py`; final: `pilot/results/noise_calib_2026-12-02_levels_detrend`). Dark + flat clips at each sweep setting; flats with steady brightness levels, per-pixel quadratic detrend in time, frame-gain correction. Fit var = α·μ + σ² in inverse-sRGB linear units, plus a 3×3 opponent-colour noise spectrum. α ≈ 2–15 × 10⁻⁵ and σ² ≈ 0; R² 0.51–0.88. Finding: the phone's processing removes most noise. Noise rises only ~2× from ISO 100 to 1600 (a raw sensor would rise ~16×), and HEVC/MCTF removes 83–95 % of temporal noise variance and leaves spatially correlated residue.
- **Restorers.**
  - Gyro RL-TV (`pilot/deblur_gyro_rltv.py`): clock offset and camera–IMU rotation from gyro vs optical flow; global-window rotation-only PSF on 4×4 tiles; RL-TV in linear light. A gyro–flow agreement gate must pass, otherwise the pass is marked failed rather than run. All Group 1 passes passed: speed correlation 0.89–0.95, vector residual 0.27–0.37.
  - NAFNet-GoPro and NAFNet-SIDD (width 64, pretrained, tiled 384 px with 64 px overlap).
  - BM3D with the calibrated generalized Anscombe transform, coloured spectrum and exact unbiased inverse (`pilot/restore_bm3d.py`).
  - Cascades SIDD→RL-TV and RL-TV→SIDD (T08).
- **Reconstruction.** Poses and scale come from each pass's original-frame COLMAP model (fixed-pose mode), so variants differ only in pixels.
  - OpenMVS 2.4 (densify at full resolution, unrefined mesh).
  - gsplat 1.5.3 3DGS (30k steps) with Open3D TSDF fusion (2 mm voxel), in two variants: all splats and opaque-only.
  - End-to-end COLMAP + ArUco scale per variant, for registration counts.
- **Scoring** (`pilot/score_objects.py`). Objects are segmented above the board plane; primitives (sphere/box) or CAD are fitted with upright placement, yaw search and ICP, with scale fixed. Metrics: symmetric unsquared Chamfer (mm), F@2/5 mm, normal consistency, dimension error, floater fraction; the bottom/contact region is excluded.
- **Orchestration** (`pilot/matrix.py`). Indexed Kubernetes jobs on Nautilus (A100 and generic GPU pools, CPU shards for BM3D). Each run is keyed by dataset version, scene, pass, chain, pose mode, backend and config hash `b198dc02935b`. Per-task status and logs live in `$ROOT/status/`, and a per-task lock stops twin jobs from duplicating work.

## 4. Results

### 4.1 Pose registration and scale

Original-frame COLMAP model per pass (`pilot/results/score_objects_tests/group{1,2}/metric/<pass>/scale.json`). Withheld marker and board-plane RMS in mm.

| Pass | G1 registered | G1 withheld marker | G1 board RMS | G2 registered | G2 withheld marker | G2 board RMS |
|---|---|---|---|---|---|---|
| T02 | 130 / 130 | 41.93 | 0.29 | 70 / 70 | 42.28 | 0.22 |
| T04 | 122 / 122 | 42.10 | 0.29 | 101 / 101 | 42.05 | 0.24 |
| T08 | 165 / 165 | 42.16 | 0.30 | 115 / 115 | 42.95 | 0.28 |
| T16 | 148 / 148 | 42.13 | 0.31 | 107 / 107 | 41.89 | 0.41 |
| T30 | 137 / 138 | 42.18 | 0.34 | 138 / 138 | 42.38 | 0.52 |
| dim | 201 / 201 | 42.27 | 0.30 | 110 / 110 | n/a (see §6) | 0.39 |
| ref | 269 / 269 | 42.34 | 0.27 | 245 / 245 | 42.19 | 0.26 |

Group 1: end-to-end COLMAP on every restored variant registered the same frames as the original (T30: 137–138 of 138). The withheld marker stayed within 0.07–0.41 mm of 42 mm. No variant caused a registration failure.

Group 2: every pass registered all of its frames, and every restored variant also registered all of its frames end to end. In end-to-end mode each restored variant's withheld marker stayed within 0.07 mm of the original frames' (T08: 42.95 → 42.95–43.02 mm; not measurable on the dim pass). The T08 marker reads 0.95 mm long, with the largest spread of any pass (edge RMSE 1.02 mm). T02, T04 and the reference also take scale from markers 1–2 alone (marker 0 is hidden by the objects there; T16, T30 and dim use 0–2), and their markers read within 0.3 mm, so the two-marker fit alone does not explain it. The T08 objects' sizes are nevertheless in line with T16 and T30 (card box and tennis ball within 0.2 mm), so a scale error is not what raises T08's score (§4.5).

### 4.2 Object accuracy, Group 1 (OpenMVS, primary)

Mean over five objects: Chamfer (mm) / F@2 mm / mean dimension error (mm). Source: `pilot/results/score_objects_tests/group1/report_group1.md` (75 meshes, 375 object rows, 0 objects missed).

| chain | T04 | T08 | T30 | dim |
|---|---|---|---|---|
| original | 0.81 / 0.94 / 1.22 | 0.77 / 0.93 / 1.19 | 1.16 / 0.85 / 1.59 | 0.83 / 0.94 / 1.07 |
| BM3D | 0.83 / 0.94 / 1.25 | 0.77 / 0.93 / 1.18 | 1.03 / 0.87 / 1.41 | 0.83 / 0.94 / 1.08 |
| NAFNet-GoPro | 0.78 / 0.94 / 1.13 | 0.82 / 0.93 / 1.18 | 1.10 / 0.86 / 1.51 | 0.85 / 0.94 / 1.06 |
| gyro RL-TV | 0.81 / 0.94 / 1.25 | 0.78 / 0.93 / 1.15 | 1.00 / 0.88 / 1.44 | 0.82 / 0.94 / 1.07 |
| NAFNet-SIDD | 0.81 / 0.94 / 1.21 | 0.78 / 0.93 / 1.16 | **0.93** / 0.89 / 1.40 | 0.84 / 0.94 / 1.05 |
| RL-TV→SIDD | | 0.77 / 0.94 / 1.13 | | |
| SIDD→RL-TV | | 0.77 / 0.93 / 1.11 | | |

**Paired change, restored minus original (mean Chamfer, mm):**
- T04: −0.03 to +0.02.
- T08: 0.00 to +0.05.
- dim: −0.01 to +0.02.
- T30: −0.06 (GoPro), −0.13 (BM3D), −0.16 (RL-TV), −0.23 (SIDD).

Only the 30 ms pass, the one with real motion blur, improves. There, a *denoiser* trained on SIDD helps most, probably because it also smooths the HEVC block and ringing artefacts that blur makes worse.

**Exposure sweep (original frames, OpenMVS):** T02 0.80 → T04 0.81 → T08 0.77 → T16 0.93 → T30 1.16 mm; dim (8 ms, ISO 1600) 0.83 mm; bright slow reference (4 ms, ISO 400) 0.85 mm, so the reference is no more accurate than the short-shutter passes and cannot serve as a better-than-test ground truth (scoring stays against nominal object geometry). Recommendation for this phone and orbit speed: keep the shutter at ≤ 8 ms and raise ISO. The phone's own denoising keeps ISO 1600 noise harmless for geometry, while 30 ms blur is not fully recoverable.

### 4.3 3DGS meshes and backend comparison

- **3DGS-TSDF is worse than OpenMVS** on every scene-1 pass: 1.2–2.1 mm vs 0.77–1.16 mm. In scene 2 the gap is smaller and depends on the object (original frames: 1.60–1.85 mm vs 1.34–1.91 mm; §4.5).
- **It is biased outward.** The reconstructed board sits +6.3 mm (all splats) and +5.1 mm (opaque) above the marker plane in scene 1 and +6.4 / +5.4 mm in scene 2, against −0.1 and −0.2 mm for OpenMVS, so objects come out 2–6 mm too large.
- **Restoration effects are inconsistent.** Scene 1: GoPro made 3DGS worse on T30 (1.47 → 2.00 mm); RL-TV→SIDD was best on T08 (1.18 mm). Scene 2: every restorer made all-splat 3DGS worse on T08 (+0.14 to +0.44 mm), while elsewhere both 3DGS variants moved −0.12 to +0.33 mm.
- **The bright reference does not help 3DGS either:** 1.38 mm (all splats) and 1.81 mm (opaque), inside the degraded passes' ranges (1.18–2.11 and 1.69–2.32 mm).
- **Opaque-only fusion** removes outward floaters but leaves interior surfaces in the baseball, which corrupt its sphere fit (Chamfer 4.1 mm).

### 4.4 Why BM3D is nearly an identity here

With the calibrated noise model, BM3D's estimated noise is 0–0.36 grey levels (of 255), and its output differs from its input by 0.29–0.43 grey levels RMS. The encoder has already removed most of the noise. BM3D also costs 470–840 s per 1080p frame on one CPU core, against ~1 s for NAFNet on a GPU. On this capture pipeline, calibrated classical denoising has nothing left to remove. That is a result about phone video, not a failure of BM3D.

### 4.5 Group 2 (scene B)

Tuna can, card-deck box, BIC lighter and tennis ball (layout: `pilot/results/score_objects_tests/group2/layout_scene2.json`, which lists the nominal-size sources and assumptions; the lighter is scored by Chamfer/F-score only, so dimension error averages the other three). Source: `pilot/results/score_objects_tests/group2/report_group2.md` (75 meshes, 300 object rows, 0 objects missed; its header reads 76 / 304 / 1 because it also lists a superseded rescoring kept for the record, §6).

**Object accuracy (OpenMVS, primary).** Mean over four objects: Chamfer (mm) / F@2 mm / mean dimension error (mm).

| chain | T04 | T08 | T30 | dim |
|---|---|---|---|---|
| original | 1.47 / 0.78 / 1.47 | 1.91 / 0.73 / 1.79 | 1.43 / 0.80 / 1.99 | 1.42 / 0.79 / 1.22 |
| BM3D | 1.42 / 0.79 / 1.45 | 1.90 / 0.73 / 1.74 | 1.44 / 0.81 / 1.98 | 1.46 / 0.80 / 1.21 |
| NAFNet-GoPro | 1.42 / 0.78 / 1.48 | 1.92 / 0.72 / 1.87 | 1.53 / 0.80 / 1.99 | 1.46 / 0.80 / 1.18 |
| gyro RL-TV | 1.50 / 0.78 / 1.48 | 1.91 / 0.73 / 1.76 | 1.42 / 0.81 / 1.99 | 1.45 / 0.79 / 1.23 |
| NAFNet-SIDD | 1.43 / 0.78 / 1.51 | 1.88 / 0.73 / 1.71 | 1.53 / 0.79 / 1.98 | 1.48 / 0.79 / 1.17 |
| RL-TV→SIDD | | 1.93 / 0.72 / 1.83 | | |
| SIDD→RL-TV | | 1.91 / 0.73 / 1.75 | | |

**Paired change, restored minus original (mean Chamfer, mm):**
- T04: −0.05 to +0.03.
- T08: −0.03 to +0.02.
- T30: −0.02 (RL-TV), 0.00 (BM3D), +0.09 (SIDD), +0.10 (GoPro).
- dim: +0.03 to +0.06.

Every change is inside the ~0.1 mm run-to-run variation (§5): in scene 2 no restorer helps or hurts, and the scene-1 gain at 30 ms does not replicate. Two differences between the scenes plausibly explain it. First, scene 2's 30 ms pass moved less: the gyro-predicted blur kernel (from the RL-TV run's per-frame log) has a median length of 6.8 px (90th percentile 15.6 px) against 10.1 px (22.8 px) in scene 1, while the short-shutter and dim passes stay at 1.0–2.7 px in both scenes. Second, scene 2's error is dominated by a surface no restorer can fix: on the original frames the glossy lighter is the worst object on every pass but T08 (1.78–3.00 mm), because stereo matching fails on its specular sides, not because of blur.

**Exposure sweep (original frames, OpenMVS):** T02 1.56 → T04 1.47 → T08 1.91 → T16 1.48 → T30 1.43 mm; dim (8 ms, ISO 1600) 1.42 mm; bright reference (4 ms, ISO 400, long) 1.34 mm. Unlike scene 1, error does not rise with shutter time. T08 is an outlier driven by two objects: the tuna can (2.53 mm against 1.02–1.42 mm on every other pass), whose shiny lid has a hole and sinks in the T08 mesh, and the tennis ball (1.83 mm against 1.12–1.63 mm), which grew a skirt of surface below it. The bright reference is the best pass but only 0.08 mm better than the dim pass, so, as in scene 1, it is not accurate enough to act as ground truth.

**Per object, mean over all 25 meshes of each backend (Chamfer mm / F@2):**

| object | OpenMVS | 3DGS-TSDF | 3DGS-TSDF opaque |
|---|---|---|---|
| tuna can (metal) | **1.64** / 0.74 | 3.31 / 0.62 | 3.91 / 0.50 |
| card-deck box | **1.13** / 0.89 | 1.43 / 0.74 | 1.25 / 0.83 |
| BIC lighter (glossy black) | 2.01 / 0.63 | **1.17** / 0.89 | 1.79 / 0.64 |
| tennis ball | **1.54** / 0.83 | **1.54** / 0.87 | 2.99 / 0.67 |

Neither backend wins on specular objects. OpenMVS recovers the metal can (1.6 mm) but only one side of the glossy lighter; 3DGS recovers the lighter (1.2 mm) but sinks the can's lid into a bowl (3.3–3.9 mm). Turntables and renders: `pilot/results/figures/heldout_dec4/` (`turntable_s2_T30.gif`, `s2_T30_overview.jpg`).

**Dimensions (original frames, OpenMVS).** The can's diameter is within −0.3 to +1.0 mm of 87.3 mm. The tennis ball reads 1.3–2.6 mm larger than its nominal 67.0 mm, plausibly its felt nap. The card box's extents read 1.7–2.4 mm larger on average (see below).

**3DGS views.** Rendered at held-out cameras, the 3DGS models look sharper than the 30 ms photos they are compared with (`s1_T30_3dgs_vs_photo.jpg`, `s2_T30_3dgs_vs_photo.jpg`): averaging many views removes most of the motion smear. That image quality does not carry over to geometry, which stays less accurate than OpenMVS in both scenes.

Earlier observation (T02 original, OpenMVS): the glossy black BIC lighter is reconstructed at the right pose and outline (≈24 mm wide, ≈83 mm tall) but only one side survives (slices 7–12 mm deep instead of 15 mm). The scorer counts the visible-but-missing side (reference-to-reconstruction 3.7 mm), and the half-shell fit shifts ≈4 mm toward the surviving side: a multi-view-stereo failure on specular surfaces, not a scoring error. 3DGS does much better on the lighter (Chamfer 1.2–1.3 mm vs 3.0 mm, F@2 0.50 for OpenMVS), but worse on the metallic tuna can (3.0–3.7 mm vs 1.0 mm): neither backend wins on specular objects. The deck box reads ≈93.7 mm tall (after T02's scale correction) against the published 91 mm, so its nominal height is suspect until measured. T04/T08/T30: original + 4 singles (+ T08 cascades); dim: original + 4 singles; T02/T16/ref: original only.

## 5. Reproduction

1. Environment: `env/versions.txt` (image, packages, vendor commits, weight hashes), `env/nautilus-envs.txt`, `env/requirements-mac-venv.txt`.
2. Data: `data/raw/<scene>/<pass>/SHA256SUMS`. The Nautilus PVC holds the same files at `/data/sharp_meshes/heldout_20261202/<scene>/<pass>/session`.
3. Any run: `python pilot/matrix.py plan pilot/heldout/dataset.json --root <root> --out <jobs> --only <stage> --chains <chain>`, then `kubectl create -f <jobs>/job_<stage>.yaml`. A single task runs locally with `python pilot/matrix.py run --root <root> --stage <stage> --index <i>`.
4. Selected comparison reproduced from its manifest into a fresh folder (`pilot/heldout/jobs_repro/`, outputs in `$ROOT/repro_20261203/`): group1 T30 original vs NAFNet-SIDD, OpenMVS. OpenMVS is not bit-deterministic (the rerun mesh is ~0.06 % smaller). Original-frame mesh, per object Chamfer first run → rerun: baseball 1.458 → 1.456, Rubik's cube 1.485 → 1.524, golf ball 1.041 → 0.995, die 1 0.449 → 0.417, die 2 1.373 → 0.947 mm (the first run had a stray surface blob on die 2); mean 1.161 → 1.068 mm. Four of five objects reproduce within 0.05 mm. NAFNet-SIDD mesh: mean 0.929 → 0.930 mm (per object within ±0.03 mm); its restored frames differ from the first run by at most 1 grey level on 0.4 % of pixels (GPU float rounding). Per-object comparisons: `pilot/results/score_objects_tests/group1/repro_20261203/*.compare.json`. So the restorer reproduces, OpenMVS varies by about ±0.05 mm per object with occasional ±0.4 mm blob outliers on small objects, and the T30 SIDD gain is 0.14–0.23 mm depending on which original run it is compared with. Consequence: mean-Chamfer differences under ~0.1 mm between chains are within run-to-run variation.

## 6. Scope changes and what was not attempted

**Not attempted:**
- Grasp and simulation transfer: Unitree Dex3-1 grasps; MuJoCo/Isaac Sim export.
- Printed CAD objects (household objects with public CAD or primitive geometry were used instead). The YCB tuna-can mesh was not used: the captured can is a different product (StarKist Solid White), so it is scored as a measured cylinder.
- Caliper measurements (a mm ruler and nominal published sizes were used instead).
- The paired-data synthesis and NAFNet fine-tuning branch.
- BAD-Gaussians.
- Controlled-pose localization in the bright reference, and pseudo-reference image metrics (PSNR/SSIM/LPIPS against reference renders).
- Dark-channel refinement and the depth-aware deblurring ablation.
- DNG burst comparison.

**Changed:**
- 2DGS was dropped after it failed on objects in November runs. 3DGS with TSDF fusion and OpenMVS replace it as the surface backends.
- Fixed poses come from each pass's own original COLMAP model rather than from reference localization.
- Ten objects and five scenes were reduced to two held-out scenes with nine objects. The laptop development scene is not counted.
- The exposure sweep is 2–30 ms at 30 fps, because 1080p is the only mode that allows 30 fps and the app offers 0.5–30 ms.
- Restoration ran only on T04, T08, T30 and the dim pass. T02, T16 and the references were reconstructed from original frames only.
- Cascades ran only as SIDD↔RL-TV on T08; the BM3D↔RL-TV and BM3D/SIDD↔GoPro cascades were dropped for time.

**Failures and incidents, recorded rather than hidden:**
- A Nautilus node failure evicted two prepare tasks; they were rerun, with partial outputs kept as `*.evicted_0603`.
- One Group 2 prepare hung for 4 h in `apt-get`; package installs are now time-bounded.
- Group 2 marker 0 was occluded, handled as described in §2.
- The Group 2 dim pass's withheld marker 3 could not be triangulated (its corners smear by 2–8 px under motion blur; fewer than four views agree within 2 px). Its scale uses markers 0–2, the withheld check is reported as unavailable, and a leave-one-out check among markers 0–2 is given instead (41.70 / 41.93 / 42.42 mm vs 42 mm; board-plane RMS 0.39 mm).
- The Group 2 reference prepare (245 frames) hit the 6 h pod limit in COLMAP exhaustive matching with 23 of 25 blocks done. It was resumed (`reconstruct_pilot.py --resume`: frames re-decoded and checked byte-equal, existing features and matches reused), and reconstructions that had been launched against the incomplete prepare were deleted.
- The first end-to-end COLMAP attempts on the two bright references' original frames stopped on partial `recon/original/e2e` folders left by interrupted runs (kept as `e2e.partial_1204`). Both were rerun with unchanged commands on 4-CPU pods (`pilot/heldout/jobs_e2eref/`). **[pending]** At the time of writing both were still in exhaustive matching (about 18 min per 50-image block on these nodes), so they may reach the 6 h pod limit before finishing. For original frames, end-to-end mode uses the same COLMAP settings and seed as the prepare step (`sfm_images.py` mirrors `reconstruct_pilot.py`), whose models registered 269/269 and 245/245 frames with withheld markers of 42.34 and 42.19 mm (§4.1).
- One Group 2 mesh (T30, NAFNet-SIDD, 3DGS opaque) first failed to detect the tuna can: its lid sank below the segmentation height, leaving a ring-shaped cluster whose centre was empty. `score_objects.py` now also accepts a cluster whose filled outline contains the expected position (used only when nothing lies within the search radius). The mesh was rescored with that rule, which also matched the can in two other 3DGS-opaque meshes (T30 RL-TV, reference); the failed scoring is kept as `runs/T30__sidd__gs3d_tsdf_opaque.superseded-ring-unmatched`.
- Four Group 2 dim BM3D shards (0, 4, 16, 33) stalled with stale locks and were rerun (`pilot/heldout/jobs_g2dbm/`).
- Sixteen Group 2 BM3D shards (T08, T30) stopped at the same moment (08:31 UTC Dec 4, a node event) and were rerun (`pilot/heldout/jobs_g2bm/`).
- An Open3D TSDF run was CPU-throttled for 3+ h on one node and rerun with `OMP_NUM_THREADS=3`; the output is kept as `gs3d.failed-omp-throttle-a10`.
- One status file reads "failed" for `group1.dim_8ms_1600.original.gs3d` even though its output exists: a duplicate job copy refused to overwrite it.
- The first noise calibration was rejected (saturated flats, negative fitted gain) and replaced, with every version kept under `pilot/results/noise_calib_2026-12-02*`.
