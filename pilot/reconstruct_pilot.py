"""Run a CPU COLMAP pilot on spaced, half-resolution phone video frames."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from check_recording import read_csv


def reconstruct(source, output, resume=False):
    """resume: continue an interrupted run in `output` (e.g. a pod killed during matching). The frames already written
    must match a fresh selection; COLMAP skips images whose features and pairs whose matches are already in the
    database, so only the remaining work is done. Nothing is overwritten."""
    images = output / "images"
    sparse = output / "sparse"
    resuming = resume and (output / "database.db").exists()
    if resuming:
        if (output / "reconstruction.json").exists() or any(sparse.iterdir()):
            raise FileExistsError(f"{output} already has a mapped model; nothing to resume")
        written = json.loads((output / "selected_frames.json").read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)
        images.mkdir()
        sparse.mkdir()
    metadata = read_csv(source / "wide_info.csv")
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    index = 0
    selected = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % 10 == 0:
            name = f"frame_{index:06d}.png"
            resized = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if resuming:
                if not np.array_equal(cv2.imread(str(images / name)), resized):
                    raise ValueError(f"{name} on disk differs from a fresh decode; cannot resume")
            elif not cv2.imwrite(str(images / name), resized):
                raise IOError(f"Could not save {name}")
            selected.append({"image": name, "frame_index": index,
                             "sensor_sec": float(metadata["sensor_sec"][index])})
        index += 1
    capture.release()
    if index != len(metadata["sensor_sec"]):
        raise ValueError("Video/metadata count mismatch")
    if resuming:
        if written != selected or len(list(images.iterdir())) != len(selected):
            raise ValueError("Selected frames on disk differ from a fresh selection; cannot resume")
    else:
        (output / "selected_frames.json").write_text(json.dumps(selected, indent=2))
    camera_params = [float(np.median(metadata[k]) / 2) for k in ("fx_px", "fy_px", "cx_px", "cy_px")]
    reader = pycolmap.ImageReaderOptions(camera_model="PINHOLE", camera_params=",".join(map(str, camera_params)))
    extraction = pycolmap.FeatureExtractionOptions(num_threads=4)
    extraction.sift.max_num_features = 4096
    matching = pycolmap.FeatureMatchingOptions(num_threads=4)
    options = pycolmap.IncrementalPipelineOptions(num_threads=4, random_seed=1234)
    database = output / "database.db"
    durations = {}
    started = time.perf_counter()
    pycolmap.extract_features(database, images, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
    durations["extract_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    pycolmap.match_exhaustive(database, matching_options=matching, device=pycolmap.Device.cpu)
    durations["match_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    models = pycolmap.incremental_mapping(database, images, sparse, options=options)
    durations["map_seconds"] = time.perf_counter() - started
    summary = {"source": str(source), "selected_frames": len(selected), "pycolmap": pycolmap.__version__,
               **({"resumed": "interrupted run continued; durations cover only the resumed part"} if resuming else {}),
               "initial_camera_params_half_resolution": camera_params, "durations": durations,
               "assumption": "Shared pinhole camera initialized from median recorded intrinsics, with focal refinement. Physical scale is unresolved.",
               "models": []}
    for model_id, model in models.items():
        model.export_PLY(output / f"sparse_points_{model_id}.ply")
        summary["models"].append({"model_id": model_id, "registered_frames": model.num_reg_images(),
                                  "points3D": model.num_points3D(), "mean_reprojection_error_px": model.compute_mean_reprojection_error()})
    (output / "reconstruction.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run in OUTPUT")
    args = parser.parse_args()
    reconstruct(args.source.resolve(), args.output.resolve(), args.resume)
