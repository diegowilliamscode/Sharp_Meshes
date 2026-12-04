"""Score a metric mesh of an object standing on the printed scale board.

Uses the same board frame as board_flatness.py (plane and hull from the 16
triangulated ArUco corners in scale.json). Two outputs:

1. Board flatness with the object's footprint masked out: samples within
   --footprint-margin-mm (in the board plane) of any sample higher than
   --object-min-mm above the board are excluded, so object walls and
   shadow-side blobs no longer count as board error.
2. Optional object geometry for --shape cylinder: a circle fitted in the board
   plane to side-wall samples gives the diameter and wall roundness, and the top
   surface height gives the object height. No CAD is needed; compare against
   caliper measurements once they exist.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pycolmap
import trimesh
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull, cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def board_frame(scale_path, model_path):
    report = json.loads(Path(scale_path).read_text())
    corners = np.concatenate([np.array(report["marker_corners_m"][k]) for k in sorted(report["marker_corners_m"])])
    centroid = corners.mean(axis=0)
    _, _, vectors = np.linalg.svd(corners - centroid)
    u_axis, v_axis, normal = vectors
    model = pycolmap.Reconstruction(model_path)
    cameras = np.array([image.projection_center() for image in model.images.values()])
    if np.mean((cameras - centroid) @ normal) < 0:
        normal, v_axis = -normal, -v_axis  # positive height = toward the cameras
    corner_uv = np.column_stack([(corners - centroid) @ u_axis, (corners - centroid) @ v_axis])
    return centroid, u_axis, v_axis, normal, corner_uv


def fit_circle(uv, iterations=5, keep_sigma=2.5):
    """Algebraic circle fit with iterative outlier trimming. Returns centre, radius, inlier mask."""
    mask = np.ones(len(uv), bool)
    for _ in range(iterations):
        x, y = uv[mask, 0], uv[mask, 1]
        a = np.column_stack([x, y, np.ones_like(x)])
        b = x ** 2 + y ** 2
        c = np.linalg.lstsq(a, b, rcond=None)[0]
        centre = c[:2] / 2
        radius = np.sqrt(c[2] + centre @ centre)
        resid = np.linalg.norm(uv - centre, axis=1) - radius
        sigma = 1.4826 * np.median(np.abs(resid[mask]))
        mask = np.abs(resid) <= keep_sigma * max(sigma, 1e-4)
    return centre, radius, mask


def score(mesh_path, scale_path, model_path, output, shape, band_mm, object_min_mm, margin_mm, clim_mm, samples, seed):
    centroid, u_axis, v_axis, normal, corner_uv = board_frame(scale_path, model_path)
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    rel = points - centroid
    uv = np.column_stack([rel @ u_axis, rel @ v_axis])
    height = rel @ normal
    hull = ConvexHull(corner_uv)
    outline = corner_uv[hull.vertices]
    inside = Polygon(outline).contains_points(uv)

    above = inside & (height > object_min_mm / 1000) & (height < 0.4)
    result = {"mesh": str(mesh_path), "faces": int(len(mesh.faces)), "surface_samples": samples, "seed": seed,
              "object_min_mm": object_min_mm, "footprint_margin_mm": margin_mm, "band_mm": band_mm}

    # Object geometry first, so a cylinder footprint can be masked as a disk.
    footprint = np.zeros(len(uv), bool)
    obj = {}
    if shape == "cylinder" and above.sum() > 1000:
        top_guess = np.percentile(height[above], 99)
        wall = above & (height > 0.15 * top_guess) & (height < 0.85 * top_guess)
        centre, radius, inl = fit_circle(uv[wall])
        r_wall = np.linalg.norm(uv[wall] - centre, axis=1) - radius
        within = above & (np.linalg.norm(uv - centre, axis=1) < 0.7 * radius)
        top = np.percentile(height[within], 95) if within.sum() > 100 else top_guess
        obj = {"shape": "cylinder", "diameter_mm": float(2 * radius * 1000), "height_mm": float(top * 1000),
               "wall_samples": int(wall.sum()), "wall_inlier_fraction": float(inl.mean()),
               "wall_radial_rms_mm": float(np.sqrt(np.mean((r_wall[inl] * 1000) ** 2))),
               "wall_radial_p95_abs_mm": float(np.percentile(np.abs(r_wall) * 1000, 95)),
               "centre_uv_mm": (centre * 1000).tolist(),
               "note": "Circle fitted in the board plane to side-wall samples between 15% and 85% of the object height; "
                       "height = 95th percentile of samples within 0.7 radius of the axis. Assumes the axis is normal to the board."}
        footprint = np.linalg.norm(uv - centre, axis=1) < radius + margin_mm / 1000
    elif shape == "box" and above.sum() > 1000:
        top_guess = np.percentile(height[above], 99)
        wall = above & (height > 0.15 * top_guess) & (height < 0.85 * top_guess)
        pts = uv[wall]
        # Trim stray samples far from the wall cluster before taking the orientation.
        med = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        pts = pts[dist < np.percentile(dist, 98)]
        (cx, cy), _, angle = cv2.minAreaRect(pts.astype(np.float32))
        theta = np.deg2rad(angle)
        axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        local = (pts - [cx, cy]) @ axes.T
        lo, hi = np.percentile(local, 1, axis=0), np.percentile(local, 99, axis=0)
        half0 = (hi - lo) / 2
        mid0 = (lo + hi) / 2
        # Each side = median position of the wall samples facing it, away from the corners,
        # so the extent follows the middle of each reconstructed wall rather than its outer noise.
        sides = np.zeros((2, 2))
        for i in range(2):
            j = 1 - i
            off = local - mid0
            band = np.abs(off[:, j]) < 0.7 * half0[j]
            sides[i] = [np.median(off[band & (off[:, i] < 0), i]), np.median(off[band & (off[:, i] > 0), i])]
        size = sides[:, 1] - sides[:, 0]
        mid = mid0 + sides.mean(axis=1)
        centre = np.array([cx, cy]) + mid @ axes
        loc_all = (uv - centre) @ axes.T
        half = size / 2
        inner = above & np.all(np.abs(loc_all) < 0.6 * half, axis=1)
        top_pts = height[inner]
        top_pts = top_pts[top_pts > 0.9 * np.percentile(top_pts, 95)] if inner.sum() > 100 else np.array([top_guess])
        top = np.median(top_pts)
        loc_wall = (pts - centre) @ axes.T
        side_dist = np.min(np.abs(np.abs(loc_wall) - half), axis=1)
        short, long_ = sorted(size * 1000)
        obj = {"shape": "box", "footprint_short_mm": float(short), "footprint_long_mm": float(long_),
               "height_mm": float(top * 1000), "wall_samples": int(wall.sum()),
               "wall_plane_rms_mm": float(np.sqrt(np.mean((side_dist * 1000) ** 2))),
               "wall_plane_p95_mm": float(np.percentile(side_dist * 1000, 95)),
               "centre_uv_mm": (centre * 1000).tolist(), "axes_uv": axes.tolist(), "extent_axes_mm": (size * 1000).tolist(),
               "note": "Rectangle oriented by a minimum-area fit to side-wall samples (15%-85% of height); "
                       "each side = median position of the wall samples facing it, away from corners. Height = median "
                       "of top-surface samples over the central 60% of the footprint. Wall RMS = distance of wall "
                       "samples to the nearest fitted side."}
        footprint = np.all(np.abs(loc_all) < half + margin_mm / 1000, axis=1)
    if above.any():
        near = cKDTree(uv[above]).query(uv, distance_upper_bound=margin_mm / 1000)[0] < np.inf
        footprint |= near
    result["object"] = obj or None

    keep = inside & ~footprint & (np.abs(height) <= band_mm / 1000)
    d = height[keep] * 1000
    pitch = 0.002
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    gu, gv = np.meshgrid(np.arange(lo[0], hi[0], pitch) + pitch / 2, np.arange(lo[1], hi[1], pitch) + pitch / 2)
    cells = np.column_stack([gu.ravel(), gv.ravel()])
    cells = cells[Polygon(outline).contains_points(cells)]
    fp_cells = np.zeros(len(cells), bool)
    if obj and obj["shape"] == "box":
        half = np.array(obj["extent_axes_mm"]) / 2000
        loc = (cells - np.array(obj["centre_uv_mm"]) / 1000) @ np.array(obj["axes_uv"]).T
        fp_cells = np.all(np.abs(loc) < half + margin_mm / 1000, axis=1)
    elif obj:
        fp_cells =np.linalg.norm(cells - np.array(obj["centre_uv_mm"]) / 1000, axis=1) < obj["diameter_mm"] / 2000 + margin_mm / 1000
    if above.any():
        fp_cells |= cKDTree(uv[above]).query(cells, distance_upper_bound=margin_mm / 1000)[0] < np.inf
    open_cells = cells[~fp_cells]
    covered = (cKDTree(uv[keep]).query(open_cells, distance_upper_bound=pitch / np.sqrt(2))[0] < np.inf) if keep.any() else np.zeros(len(open_cells), bool)
    a = np.abs(d)
    result["board"] = {
        "scored_samples": int(keep.sum()),
        "masked_footprint_fraction_of_board": float(fp_cells.mean()),
        "coverage_fraction_outside_footprint": float(covered.mean()) if len(open_cells) else 0.0,
        "rms_mm": float(np.sqrt(np.mean(d ** 2))) if keep.any() else None,
        "median_abs_mm": float(np.median(a)) if keep.any() else None,
        "p95_abs_mm": float(np.percentile(a, 95)) if keep.any() else None,
        "fraction_within_mm": {str(t): float(np.mean(a <= t)) if keep.any() else None for t in (1, 2, 5)},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "object_on_board.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    if keep.any():
        sc = ax.scatter(uv[keep, 0] * 1000, uv[keep, 1] * 1000, c=d, s=1, cmap="coolwarm", vmin=-clim_mm, vmax=clim_mm, rasterized=True)
        fig.colorbar(sc, ax=ax, label="signed distance to board plane (mm, + toward cameras)")
    closed = np.vstack([outline, outline[:1]]) * 1000
    ax.plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    if obj and obj["shape"] == "cylinder":
        t = np.linspace(0, 2 * np.pi, 200)
        c, r = np.array(obj["centre_uv_mm"]), obj["diameter_mm"] / 2
        ax.plot(c[0] + r * np.cos(t), c[1] + r * np.sin(t), "k--", lw=1)
    elif obj:
        h = np.array(obj["extent_axes_mm"]) / 2
        box = np.array([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]], [-h[0], -h[1]]]) @ np.array(obj["axes_uv"])
        box += np.array(obj["centre_uv_mm"])
        ax.plot(box[:, 0], box[:, 1], "k--", lw=1)
    ax.set_aspect("equal")
    ax.set_xlabel("board u (mm)")
    ax.set_ylabel("board v (mm)")
    title = f"board RMS {result['board']['rms_mm']:.2f} mm (object masked)" if keep.any() else "no board surface"
    if obj and obj["shape"] == "cylinder":
        title += f" · Ø {obj['diameter_mm']:.1f} mm, h {obj['height_mm']:.1f} mm"
    elif obj:
        title += f" · {obj['footprint_short_mm']:.1f} × {obj['footprint_long_mm']:.1f} × {obj['height_mm']:.1f} mm"
    ax.set_title(title)
    fig.savefig(output / "object_on_board.png", dpi=150)
    print(json.dumps({"object": result["object"], "board": result["board"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("scale_json", type=Path)
    parser.add_argument("model", type=Path, help="metric COLMAP sparse model (for the camera side of the plane)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--shape", choices=["none", "cylinder", "box"], default="none")
    parser.add_argument("--band-mm", type=float, default=20.0)
    parser.add_argument("--object-min-mm", type=float, default=8.0)
    parser.add_argument("--footprint-margin-mm", type=float, default=10.0)
    parser.add_argument("--clim-mm", type=float, default=5.0)
    parser.add_argument("--samples", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    score(args.mesh, args.scale_json, args.model, args.output, args.shape, args.band_mm, args.object_min_mm,
          args.footprint_margin_mm, args.clim_mm, args.samples, args.seed)
