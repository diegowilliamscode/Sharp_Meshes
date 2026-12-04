"""Independent COLMAP poses for a restored frame variant (end-to-end pose mode).

Uses the same settings as pilot/reconstruct_pilot.py: shared PINHOLE camera
initialized from the median recorded intrinsics at half resolution, CPU SIFT
(4096 features), exhaustive matching, incremental mapping with seed 1234.
Writes <output>/images (symlink), <output>/sparse/<id>, and reconstruction.json,
the layout pilot/scale_reconstruction.py expects.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap

from check_recording import read_csv


def reconstruct(session, images, selected_json, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").symlink_to(images.resolve(), target_is_directory=True)
    (output / "sparse").mkdir()
    shutil.copy(selected_json, output / "selected_frames.json")
    attempted = sorted(p.name for p in images.glob("*.png"))
    metadata = read_csv(session / "wide_info.csv")
    camera_params = [float(np.median(metadata[k]) / 2) for k in ("fx_px", "fy_px", "cx_px", "cy_px")]
    reader = pycolmap.ImageReaderOptions(camera_model="PINHOLE", camera_params=",".join(map(str, camera_params)))
    extraction = pycolmap.FeatureExtractionOptions(num_threads=4)
    extraction.sift.max_num_features = 4096
    matching = pycolmap.FeatureMatchingOptions(num_threads=4)
    options = pycolmap.IncrementalPipelineOptions(num_threads=4, random_seed=1234)
    database = output / "database.db"
    durations = {}
    started = time.perf_counter()
    pycolmap.extract_features(database, output / "images", camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
    durations["extract_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    pycolmap.match_exhaustive(database, matching_options=matching, device=pycolmap.Device.cpu)
    durations["match_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    models = pycolmap.incremental_mapping(database, output / "images", output / "sparse", options=options)
    durations["map_seconds"] = time.perf_counter() - started
    summary = {"images": str(images), "attempted_frames": len(attempted), "pycolmap": pycolmap.__version__,
               "initial_camera_params_half_resolution": camera_params, "durations": durations, "models": []}
    for model_id, model in models.items():
        model.export_PLY(output / f"sparse_points_{model_id}.ply")
        summary["models"].append({"model_id": model_id, "registered_frames": model.num_reg_images(),
                                  "points3D": model.num_points3D(),
                                  "mean_reprojection_error_px": model.compute_mean_reprojection_error()})
    (output / "reconstruction.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Sensor Recorder session folder (for wide_info.csv)")
    parser.add_argument("images", type=Path, help="variant images folder (same names as the original)")
    parser.add_argument("selected_json", type=Path, help="original selected_frames.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct(args.session, args.images, args.selected_json, args.output)
