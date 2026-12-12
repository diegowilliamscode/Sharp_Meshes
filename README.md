# Sharp Meshes from Shaky Cameras

ECE 253 final project (UC San Diego, Fall 2026), Diego Williams.

**Question.** Does deblurring or denoising handheld phone video before 3D reconstruction give a more accurate metric mesh? Which shutter, ISO and restorer should you use?

**Answer.** On this phone, rarely. Keep the shutter short and accept a high ISO. Restoration helped only on the most blurred pass of one scene (30 ms, ~10 px blur): NAFNet-SIDD brought mean Chamfer from 1.16 to 0.93 mm. Everywhere else it stayed within the ±0.1 mm run-to-run variation. The phone's HEVC encoder already removes 83–95 % of temporal noise. The reconstruction backend (OpenMVS 1.18 mm vs. 3DGS-TSDF 1.66 mm) and specular materials matter more than any restorer.

- Final report (ICASSP format): [`report/main.pdf`](report/main.pdf), source in [`report/`](report/)
- Proposal: [`ECE253_Proposal_Sharp_Meshes.pdf`](ECE253_Proposal_Sharp_Meshes.pdf)

## What is compared

| Artifact | Classical method | Learned method |
|---|---|---|
| A1 motion blur | Gyro-driven Richardson–Lucy + TV (`pilot/deblur_gyro_rltv.py`) | NAFNet-GoPro (`pilot/deblur_nafnet.py`) |
| A2 noise | Calibrated GAT + BM3D (`pilot/calibrate_noise.py`, `pilot/restore_bm3d.py`) | NAFNet-SIDD (`pilot/deblur_nafnet.py`) |
| A1 + A2 | Cascades SIDD→RL-TV and RL-TV→SIDD | |

Each variant is reconstructed with the same camera poses, taken from COLMAP on that pass's original frames, so only the pixels change. Two backends are used: OpenMVS, and 3DGS (gsplat) with TSDF fusion. Every object is scored against its known geometry (Chamfer, F-score, dimensions). A MuJoCo grasp-transfer test then plans grasps on each reconstruction and executes them on the true objects.

## Repository layout

```
pilot/                  pipeline code
  decode_frames.py        every 10th video frame -> lossless PNG
  calibrate_noise.py      dark/flat clips -> var = alpha*mu + sigma^2, colour noise spectrum
  deblur_gyro_rltv.py     gyro/flow sync, per-tile gyro PSF, RL-TV deconvolution
  deblur_nafnet.py        tiled NAFNet (GoPro / SIDD weights)
  restore_bm3d.py         GAT + correlated-noise BM3D + exact unbiased inverse
  reconstruct_pilot.py    COLMAP prepare (features, matching, mapping)
  scale_reconstruction.py ArUco metric scale with a withheld check marker
  sfm_images.py           end-to-end COLMAP per restored variant
  score_objects.py        segment objects above the board, fit known shapes, score
  matrix.py               plans and runs every (scene, pass, chain, backend) task as indexed Kubernetes jobs
  heldout/dataset.json    dataset manifest; heldout/jobs*/ the exact job manifests that were run
  results/                metrics, reports and calibration (frames, meshes and models are not versioned)
sim/                    reconstruction -> MuJoCo: segmentation, properties, grasp transfer, splat rendering
env/                    pinned versions: container image, packages, vendored commits, weight hashes
report/                 LaTeX source and figures of the final report
```

## Dataset

The data covers two held-out tabletop scenes (nine objects of known size) on a 42 mm ArUco board. Each scene has seven passes, recorded with an iPhone 17 Pro Max at 1080p30 with shutter, ISO, focus and white balance locked and the gyro logged at 100 Hz:

| Pass | T02 | T04 | T08 | T16 | T30 | Dim | Bright reference |
|---|---|---|---|---|---|---|---|
| Shutter / ISO | 2 ms / 1600 | 4 / 800 | 8 / 400 | 16 / 200 | 30 / 100 | 8 / 1600 | 4 / 400, slow |

There are also dark and flat-field clips at every setting for noise calibration. That makes 2,059 decoded frames in total.

The raw exports (~750 MB) are too large for git. They are listed in `pilot/heldout/dataset.json`, documented in `data/raw/<scene>/notes.txt`, and checksummed with `data/raw/<scene>/<pass>/SHA256SUMS`. Place them under `data/raw/` to rerun the pipeline.

## Reproduce

1. **Environment.** See `env/versions.txt`. The GPU stages used `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel` with three envs: `py` (torch, pycolmap, bm3d, OpenCV), `gs` (gsplat 1.5.3, Open3D 0.19) and `openmvs` (OpenMVS 2.4). Local scoring uses `env/requirements-mac-venv.txt`. NAFNet code and weights are pinned by commit and SHA-256 in `env/versions.txt`.
2. **Plan jobs** for a stage and restoration chain:
   ```bash
   python pilot/matrix.py plan pilot/heldout/dataset.json --root <root> --out <jobs> --only <stage> --chains <chain>
   kubectl create -f <jobs>/job_<stage>.yaml
   ```
3. **Run one task locally** instead:
   ```bash
   python pilot/matrix.py run --root <root> --stage <stage> --index <i>
   ```
4. **Score** the meshes with `pilot/score_objects.py`. Layouts and nominal sizes are in `pilot/results/score_objects_tests/group{1,2}/layout_*.json`.
5. **Grasp transfer** (scene 2, one task per OpenMVS mesh on the cluster; packages in `sim/requirements.txt`):
   ```bash
   kubectl create -f sim/cluster/job_transfer_v3.yaml   # tasks: sim/cluster/tasks_group2_v3.json
   python sim/summarise_transfer.py <transfer_results_dir> <out_prefix>
   python sim/transfer_video.py <mesh_assets_dir> T08 <out.mp4> --label "T08, BM3D"
   ```
   The true object poses come from `sim/true_poses.py`; splat-rendered episodes from `sim/splat_video.py` (`sim/cluster/job_splat_video.yaml`).
6. **Build the report:**
   ```bash
   cd report && latexmk -pdf main.tex
   ```

Every run is keyed by dataset version, scene, pass, chain, pose mode, backend and config hash `b198dc02935b`. OpenMVS is not bit-deterministic: a rerun of the same job varies mean Chamfer by about 0.1 mm.
