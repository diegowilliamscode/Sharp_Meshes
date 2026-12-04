# First phone capture · November 18, 2026

The recording supports continued processing. COLMAP recovered one connected sparse reconstruction from all 63 selected views. The original session is archived under `data/raw/pilot/shake_test/SR_2026-11-18_15-06-00/`, with all six files verified against the supplied Downloads folder using SHA-256.

## Capture checks

- Video duration is 21 seconds. All 630 frames decoded and have matching camera metadata. Actual resolution is 1920 × 1080. The settings requested 1920 × 1440, while the camera header and video agree on 1080p.
- Camera intervals are 33.333–33.334 ms. Gyro recorded 2,107 samples at a median rate of 100.35 Hz. Neither stream has intervals exceeding 1.5 times its nominal interval, and the camera record slots are contiguous.
- Relative video presentation times match relative camera timestamps to within 0.0011 ms. This checks video indexing. Camera-to-gyro timing, sensor axes, rolling-shutter timing, and optical stabilization effects remain uncalibrated.
- The gyro begins 21.47 ms after the first camera timestamp. Exclude the first frame from analyses needing gyro coverage around that exposure.
- Recorded exposure is 5.007 ms throughout. ISO varies from 204.992 to 645.672 with a median of 459.631. This is an automatic-exposure pilot, with brightness compensation varying as the camera moves.
- All four board IDs were detected together in five of eleven inspected frames. Every inspected frame contained at least one marker. The user confirmed the printed marker side is 42 mm and the check line is 100 mm.
- Recorded focal length varies from 1293.47 to 1307.05 px. The first pose-recovery test approximates this using a shared pinhole camera initialized at the median intrinsics, with focal refinement.
- The lowest angular-motion window of about one second is at the start, with RMS rate 0.079 rad/s. A future gyro-bias calibration should use a supported, stationary phone for several seconds.

The operator described a left/forward arc, a right/forward arc, a forward/upward arc, a pause, then upward, rightward, and leftward movement. The contact sheet shows changing views of the keyboard and board. Gyro and optical-motion traces show repeated direction changes. Optical flow also responds to translation, so the plot alone does not establish precise sensor synchronization.

## Sparse reconstruction

One frame in ten was sampled and reduced to 960 × 540 pixels. PyCOLMAP 4.2.1 used CPU SIFT, exhaustive matching, and incremental mapping with four threads and random seed 1234.

- 63 of 63 selected views registered into one model.
- 6,453 scene points triangulated.
- Mean reprojection error is 0.585 pixels at the reduced image resolution.
- Feature extraction took 7.22 seconds, matching 5.64 seconds, and mapping 9.68 seconds, totaling 22.54 seconds. Video extraction and plotting are outside this timing.

The reconstruction includes the laptop, board, and surrounding scene. The subsequent marker check establishes metric scale using the user-confirmed print dimensions. Laptop geometric accuracy and surface reconstruction remain to be established. The glossy screen and repeated keyboard texture warrant checking when evaluating geometry. A 2DGS model and triangle mesh have yet to be generated.

## Artifacts

- `contact-sheet.jpg` shows sampled camera views.
- `motion-and-exposure.png` shows gyro axes, median image motion, exposure, and ISO on the camera-relative time axis.
- `quality.json` and `frames.jsonl` contain the capture checks and per-frame metadata.
- `colmap/sparse/0/` contains the recovered camera and point model. `colmap/sparse_points_0.ply` contains the colored sparse points.
- `sparse-reconstruction.png` shows the recovered camera path and scene points in arbitrary SfM units. Axiswise outliers are hidden in this preview only.
- `colmap/reconstruction.json`, `colmap/selected_frames.json`, and `colmap.log` preserve timing, configuration assumptions, frame selection, and processing logs.

To repeat from the project directory, use the project Python environment. Choose a new reconstruction output directory to preserve the previous run.

```sh
MPLCONFIGDIR=/private/tmp/sharp-mpl .venv/bin/python pilot/check_recording.py data/raw/pilot/shake_test/SR_2026-11-18_15-06-00 pilot/results/SR_2026-11-18_15-06-00
MPLCONFIGDIR=/private/tmp/sharp-mpl .venv/bin/python pilot/reconstruct_pilot.py data/raw/pilot/shake_test/SR_2026-11-18_15-06-00 pilot/results/SR_2026-11-18_15-06-00/colmap-repeat
```

## Metric scale check

The user confirmed the printed marker edges are 42 mm and the check line is 100 mm. Marker corners were detected and refined in the 63 reconstruction images, triangulated with the recovered camera poses, and filtered at two pixels of reprojection error.

Markers 0–2 set the scale using the median of their twelve reconstructed edges. The resulting scale is **0.0668011 meters per original SfM unit**. Marker 3 was withheld from this fit. Its four edges measure **41.696, 42.438, 41.643, and 42.354 mm**, with a mean of **42.033 mm** and an edge RMSE of **0.366 mm** relative to 42 mm. The sixteen marker corners have a best-fit plane RMS distance of **0.382 mm**.

The withheld marker shares the camera solution with the fitted markers, so this is a consistency check on the board. Laptop surface accuracy still requires evaluation. The 100 mm check line is user-confirmed and its endpoints have yet to be measured in the reconstruction.

The scaled COLMAP model is in `metric/sparse/0/`, and the colored sparse points in meters are in `metric/sparse_points_meters.ply`. Coordinates use the original world origin and axis directions. `metric/scale.json` records the observations, fitted dimensions, and assumptions. Reloading the model verified all 6,453 point coordinates, all 63 registered views, and preservation of reprojection error.

```sh
.venv/bin/python pilot/scale_reconstruction.py pilot/results/SR_2026-11-18_15-06-00/colmap pilot/results/SR_2026-11-18_15-06-00/metric-repeat --marker-side-mm 42
```

The next reconstruction step is surface training and mesh extraction.
