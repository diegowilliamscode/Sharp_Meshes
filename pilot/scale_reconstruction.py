"""Scale a COLMAP model using triangulated ArUco marker corners."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares


def triangulate(observations):
    matrices = np.array([item[0] for item in observations])
    pixels = np.array([item[1] for item in observations])
    equations = np.concatenate([
        pixels[:, 0, None] * matrices[:, 2] - matrices[:, 0],
        pixels[:, 1, None] * matrices[:, 2] - matrices[:, 1],
    ])
    _, _, vectors = np.linalg.svd(equations)
    initial = vectors[-1, :3] / vectors[-1, 3]

    def residual(point, projections, targets):
        projected = projections @ np.append(point, 1)
        return (projected[:, :2] / projected[:, 2, None] - targets).ravel()

    fit = least_squares(residual, initial, args=(matrices, pixels), loss="soft_l1", f_scale=1)
    errors = np.linalg.norm(residual(fit.x, matrices, pixels).reshape(-1, 2), axis=1)
    inliers = errors < 2
    if np.sum(inliers) < 4:
        raise ValueError("Fewer than four views support a marker corner within two pixels")
    fit = least_squares(residual, fit.x, args=(matrices[inliers], pixels[inliers]))
    if not fit.success:
        raise ValueError("Corner triangulation did not converge")
    projected = matrices[inliers] @ np.append(fit.x, 1)
    if np.any(projected[:, 2] <= 0):
        raise ValueError("Triangulated corner is behind a camera")
    error = np.linalg.norm(residual(fit.x, matrices[inliers], pixels[inliers]).reshape(-1, 2), axis=1)
    return fit.x, {"observations": len(observations), "inliers": int(np.sum(inliers)),
                   "rms_error_px": float(np.sqrt(np.mean(error ** 2)))}


def scale(source, output, side_mm):
    if not np.isfinite(side_mm) or side_mm <= 0:
        raise ValueError("Marker side must be positive and finite")
    if output.exists():
        raise FileExistsError(output)
    model = pycolmap.Reconstruction(source / "sparse/0")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), parameters)
    observations = {(marker, corner): [] for marker in range(4) for corner in range(4)}
    for image in model.images.values():
        camera = model.cameras[image.camera_id]
        if camera.model_name != "PINHOLE":
            raise ValueError("This triangulation expects an undistorted pinhole model")
        pixels = cv2.imread(str(source / "images" / image.name))
        if pixels is None:
            raise ValueError(f"Missing image {image.name}")
        corners, ids, _ = detector.detectMarkers(pixels)
        if ids is None:
            continue
        projection = camera.calibration_matrix() @ image.cam_from_world().matrix()
        for marker_corners, marker in zip(corners, ids.ravel()):
            if int(marker) not in range(4):
                continue
            for corner, point in enumerate(marker_corners[0]):
                observations[int(marker), corner].append((projection, point))
    # A marker hidden by an object (or out of frame) in most views cannot be triangulated; it is skipped and
    # recorded instead of failing the pass. Scale is fitted on whichever of markers 0-2 remain; 3 stays withheld.
    points, quality, skipped = {}, {}, {}
    for marker in range(4):
        try:
            if min(len(observations[marker, corner]) for corner in range(4)) < 4:
                raise ValueError(f"seen in {len(observations[marker, 0])} views (fewer than four)")
            results = [triangulate(observations[marker, corner]) for corner in range(4)]
        except ValueError as error:
            skipped[marker] = str(error)
            continue
        points[marker] = np.array([result[0] for result in results])
        quality[marker] = [result[1] for result in results]
    fit_ids = [marker for marker in (0, 1, 2) if marker in points]
    if not fit_ids:
        raise ValueError(f"No scale marker (0-2) could be triangulated: {skipped}")
    # If marker 3 itself cannot be triangulated (e.g. its corners smear under motion blur), the scale from markers
    # 0-2 is still written, the withheld check is reported as unavailable, and a leave-one-out check is added.
    lengths = {marker: np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
               for marker, corners in points.items()}
    training_lengths = np.concatenate([lengths[marker] for marker in fit_ids])
    meters_per_unit = side_mm / 1000 / float(np.median(training_lengths))
    reconstructed_mm = {marker: (values * meters_per_unit * 1000).tolist()
                        for marker, values in lengths.items()}
    all_corners = np.concatenate(list(points.values())) * meters_per_unit * 1000
    _, _, vectors = np.linalg.svd(all_corners - np.mean(all_corners, axis=0))
    plane_distances = (all_corners - np.mean(all_corners, axis=0)) @ vectors[-1]
    holdout_error = np.array(reconstructed_mm[3]) - side_mm if 3 in points else None
    leave_one_out = {}
    if 3 not in points and len(fit_ids) > 1:
        for marker in fit_ids:
            others = np.concatenate([lengths[m] for m in fit_ids if m != marker])
            leave_one_out[str(marker)] = float(np.mean(lengths[marker]) * side_mm / np.median(others))
    report = {
        "confirmed_marker_edge_mm": side_mm,
        "scale_fit_marker_ids": fit_ids, "withheld_scale_check_marker_id": 3,
        "skipped_markers": {str(marker): reason for marker, reason in skipped.items()},
        "meters_per_original_sfm_unit": meters_per_unit,
        "reconstructed_marker_edges_mm": reconstructed_mm,
        "withheld_marker_mean_edge_mm": float(np.mean(reconstructed_mm[3])) if 3 in points else None,
        "withheld_marker_edge_rmse_mm": float(np.sqrt(np.mean(holdout_error ** 2))) if 3 in points else None,
        **({"leave_one_out_mean_edge_mm": leave_one_out} if leave_one_out else {}),
        "board_corner_plane_rms_mm": float(np.sqrt(np.mean(plane_distances ** 2))),
        "triangulation_quality_at_960x540": quality,
        "marker_corners_m": {marker: (corners * meters_per_unit).tolist() for marker, corners in points.items()},
        "limitations": ["Scale assumes the user-confirmed printed edge size.",
                        "Marker 3 is withheld from scale fitting, but shares camera poses with the other markers.",
                        "The 100 mm line was confirmed by the user; its endpoints have not been measured in the reconstruction.",
                        "The sparse reconstruction and board check do not establish laptop surface accuracy."],
    }
    model.transform(pycolmap.Sim3d(meters_per_unit, pycolmap.Rotation3d(), np.zeros(3)))
    output.mkdir(parents=True)
    (output / "sparse/0").mkdir(parents=True)
    model.write(output / "sparse/0")
    model.export_PLY(output / "sparse_points_meters.ply")
    (output / "scale.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("marker_corners_m", "triangulation_quality_at_960x540")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--marker-side-mm", type=float, required=True)
    args = parser.parse_args()
    scale(args.source, args.output, args.marker_side_mm)
