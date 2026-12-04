"""Score a metric mesh against the printed scale board, a physically flat reference.

The board plane and extent come from the 16 triangulated ArUco corners in
scale.json (same metric frame as the mesh). Area-weighted surface samples whose
projection falls inside the corner hull and within --band-mm of the plane are
scored by signed distance to the plane. The 16 corners are also scored by their
distance to the nearest mesh sample.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pycolmap
import trimesh
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull, cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def score(mesh_path, scale_path, model_path, output, band_mm, clim_mm, samples, seed):
    report = json.loads(Path(scale_path).read_text())
    corners = np.concatenate([np.array(report["marker_corners_m"][k]) for k in sorted(report["marker_corners_m"])])
    centroid = corners.mean(axis=0)
    _, _, vectors = np.linalg.svd(corners - centroid)
    u_axis, v_axis, normal = vectors
    model = pycolmap.Reconstruction(model_path)
    cameras = np.array([image.projection_center() for image in model.images.values()])
    if np.mean((cameras - centroid) @ normal) < 0:
        normal, v_axis = -normal, -v_axis  # positive distance = toward the cameras

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    rel = points - centroid
    uv = np.column_stack([rel @ u_axis, rel @ v_axis])
    dist = rel @ normal
    corner_uv = np.column_stack([(corners - centroid) @ u_axis, (corners - centroid) @ v_axis])
    hull = ConvexHull(corner_uv)
    outline = corner_uv[hull.vertices]
    inside = Polygon(outline).contains_points(uv)
    band = band_mm / 1000
    keep = inside & (np.abs(dist) <= band)
    d_mm = dist[keep] * 1000

    # Coverage: 2 mm grid cells inside the hull that receive at least one kept sample.
    pitch = 0.002
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    gu, gv = np.meshgrid(np.arange(lo[0], hi[0], pitch) + pitch / 2, np.arange(lo[1], hi[1], pitch) + pitch / 2)
    cells = np.column_stack([gu.ravel(), gv.ravel()])
    cells = cells[Polygon(outline).contains_points(cells)]
    covered = cKDTree(uv[keep]).query(cells, distance_upper_bound=pitch / np.sqrt(2))[0] < np.inf if keep.any() else np.zeros(len(cells), bool)

    near = cKDTree(points).query(corners)[0] * 1000
    absd = np.abs(d_mm)
    result = {
        "mesh": str(mesh_path), "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
        "surface_samples": samples, "seed": seed, "band_mm": band_mm,
        "board_hull_area_cm2": float(hull.volume * 1e4),
        "in_hull_samples": int(inside.sum()), "scored_samples": int(keep.sum()),
        "in_hull_outside_band_fraction": float(1 - keep.sum() / max(inside.sum(), 1)),
        "coverage_fraction_2mm_cells": float(covered.mean()) if len(cells) else 0.0,
        "signed_mean_mm": float(d_mm.mean()) if keep.any() else None,
        "median_abs_mm": float(np.median(absd)) if keep.any() else None,
        "rms_mm": float(np.sqrt(np.mean(d_mm ** 2))) if keep.any() else None,
        "p95_abs_mm": float(np.percentile(absd, 95)) if keep.any() else None,
        "fraction_within_mm": {str(t): float(np.mean(absd <= t)) if keep.any() else None for t in (1, 2, 5)},
        "corner_to_mesh_mm": {"mean": float(near.mean()), "median": float(np.median(near)), "max": float(near.max())},
        "reference": {"source": str(scale_path), "corner_plane_rms_mm": report["board_corner_plane_rms_mm"],
                      "note": "Plane and hull from triangulated marker corners in the same metric frame; "
                              "assumes the printed board was flat. Corner-to-mesh distance uses nearest surface sample."},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "board_flatness.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    if keep.any():
        sc = ax.scatter(uv[keep, 0] * 1000, uv[keep, 1] * 1000, c=d_mm, s=1, cmap="coolwarm",
                        vmin=-clim_mm, vmax=clim_mm, rasterized=True)
        fig.colorbar(sc, ax=ax, label="signed distance to board plane (mm, + toward cameras)")
    closed = np.vstack([outline, outline[:1]]) * 1000
    ax.plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    ax.plot(corner_uv[:, 0] * 1000, corner_uv[:, 1] * 1000, "k+", ms=6)
    ax.set_aspect("equal")
    ax.set_xlabel("board u (mm)")
    ax.set_ylabel("board v (mm)")
    rms = result["rms_mm"]
    ax.set_title(f"{Path(mesh_path).name}: RMS {rms:.2f} mm, coverage {result['coverage_fraction_2mm_cells']:.0%}"
                 if rms is not None else f"{Path(mesh_path).name}: no surface on board")
    fig.savefig(output / "board_error_map.png", dpi=150)
    print(json.dumps({k: v for k, v in result.items() if k != "reference"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("scale_json", type=Path)
    parser.add_argument("model", type=Path, help="metric COLMAP sparse model (for camera side of the plane)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--band-mm", type=float, default=20.0)
    parser.add_argument("--clim-mm", type=float, default=5.0)
    parser.add_argument("--samples", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    score(args.mesh, args.scale_json, str(args.model), args.output, args.band_mm, args.clim_mm, args.samples, args.seed)
