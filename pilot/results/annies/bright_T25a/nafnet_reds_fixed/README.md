# Does deblurring improve the measured box height?

On November 20, 2026, NAFNet-REDS was tested on the bright 25 ms pasta-box pass. The physical reference was 38 × 93 × 188 mm (depth × width × height). The cardboard varies by about 1 mm with measurement location. Absolute height error was the primary endpoint.

## Matched results

**First reconstruction pair.** Original and restored heights were 193.68 and 193.56 mm, giving absolute height errors of 5.68 and 5.56 mm. Board RMS was 0.86 and 1.78 mm over 39.8% and 39.8% of the board outside the object footprint.

**Repeat reconstruction pair.** Original and restored heights were 193.73 and 193.68 mm, giving absolute height errors of 5.73 and 5.68 mm. Board RMS was 1.01 and 1.59 mm over 39.7% and 39.9% of the board outside the object footprint.

The repeat rebuilt the meshes from the same input images and cameras. Both runs use the same single physical capture. The earlier Mac original measured 193.82 mm tall using Metal depth estimation. The paired differences above use fresh CUDA baselines.

## Inputs and reproduction

1. Use the 83 frame IDs in the original COLMAP manifest. Decode lossless, full-resolution 1920 × 1440 PNGs with the original video decoder. Verify each 0.5× OpenCV INTER_AREA resize byte-for-byte against the original COLMAP image. The default Linux video decode failed this check on frame zero.
2. Run the frozen NAFNet-REDS width-64 checkpoint with the project deblurring script and its `--decoded-frames` option. The model used 384 px tiles with 64 px overlap and processed 2,490 tiles on a Nautilus TITAN RTX. No tile triggered the existing numerical divergence criterion.
3. Reuse the same 82 registered poses and marker-derived scale for original and restored images. Use the same Linux CUDA build of OpenMVS 2.4.0 (`cuda12_haffc615_54`), resolution level 0 and three threads for both variants. Use the unrefined triangle meshes. Repeat both reconstructions from scratch in fresh directories.
4. Run `pilot/object_on_board.py --shape box` with the original scale and sparse model, 2,000,000 sampled surface points, and seed 1234. Both mesh renders use camera frame 120 with an identical 0.245 m crop radius.

The [full comparison](comparison.json) contains unrounded results. The [paired mesh render](mesh_pair.png) and per-variant meshes and scores in `fixed/` and `repeat/` are local copies. `inputs.sha256`, `decoded.sha256` and `outputs.sha256` identify the files. The full restored images, OpenMVS logs, shell commands and intermediates are on the Nautilus `ddw004-datasets` volume at `/data/sharp_meshes/annies_25ms_20261120_1703`.
