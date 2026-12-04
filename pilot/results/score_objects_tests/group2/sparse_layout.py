"""Locate the objects of a held-out scene from COLMAP sparse points, in the scorer's board frame.

  .venv/bin/python pilot/results/score_objects_tests/group2/sparse_layout.py <metric_dir> [<metric_dir> ...] --out <png>

Each metric_dir holds scale.json, sparse/0 and sparse_points_meters.ply (pilot/scale_reconstruction.py output).
Points are put in the frame pilot/score_objects.py uses (origin = board centre, +u = marker 0 -> marker 2,
h toward the cameras). Points 4..200 mm above the board inside the board region are gridded at 4 mm, and the
8-connected cells form clusters. For each cluster it prints the centroid, oriented footprint (PCA extents,
2.5-97.5 percentile) and the 98th-percentile height, the numbers used to place objects in layout_sceneN.json.
Sparse points are biased (textured surfaces only), so footprints are rough; heights are usually good.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import trimesh
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # pilot/
import score_objects as so  # noqa: E402

MM = 1e-3
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("metric", nargs="+", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--cell-mm", type=float, default=4)
ap.add_argument("--min-h-mm", type=float, default=4)
ap.add_argument("--min-points", type=int, default=15)
a = ap.parse_args()
if a.out.exists():
    sys.exit(f"refusing to overwrite {a.out}")

fig, axes = plt.subplots(1, len(a.metric), figsize=(6.5 * len(a.metric), 6), squeeze=False)
for ax, m in zip(axes[0], a.metric):
    frame = so.layout_frame(m / "scale.json", m / "sparse" / "0")
    P = so.to_board(frame, np.asarray(trimesh.load(m / "sparse_points_meters.ply").vertices)) / MM
    lo, hi = frame["corner_uv"].min(0) / MM - 60, frame["corner_uv"].max(0) / MM + 60
    inside = np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)
    board = inside & (np.abs(P[:, 2]) < 3)
    above = inside & (P[:, 2] > a.min_h_mm) & (P[:, 2] < 200)
    Q = P[above]
    ij = np.floor((Q[:, :2] - lo) / a.cell_mm).astype(int)
    shape = np.ceil((hi - lo) / a.cell_mm).astype(int) + 1
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_closing(occ, iterations=1), structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    print(f"== {m}  u_anchor: {frame['u_anchor']}  board points |h|<3 mm: {board.sum()}  "
          f"(median h {np.median(P[board, 2]):+.2f} mm)")
    print("   marker centres uv mm:", {k: np.round(v / MM, 1).tolist() for k, v in frame["marker_uv"].items()})
    rows = []
    for k in range(1, n + 1):
        q = Q[pl == k]
        if len(q) < a.min_points:
            continue
        c = q[:, :2].mean(0)
        w, V = np.linalg.eigh(np.cov((q[:, :2] - c).T))
        proj = (q[:, :2] - c) @ V[:, ::-1]
        ext = np.percentile(proj, 97.5, axis=0) - np.percentile(proj, 2.5, axis=0)
        ang = np.degrees(np.arctan2(V[1, -1], V[0, -1])) % 180
        rows.append((c, ext, ang, np.percentile(q[:, 2], 98), len(q)))
    rows.sort(key=lambda r: -r[4])
    for c, ext, ang, h, npts in rows:
        print(f"   uv ({c[0]:+7.1f}, {c[1]:+7.1f})  footprint {ext[0]:5.1f} x {ext[1]:5.1f} mm  long axis {ang:5.1f} deg  "
              f"h98 {h:5.1f} mm  points {npts}")
    s = ax.scatter(Q[:, 0], Q[:, 1], c=Q[:, 2], s=2, cmap="viridis", vmin=0, vmax=100)
    ax.scatter(P[board, 0], P[board, 1], s=0.3, c="0.8", zorder=0)
    for k, v in frame["marker_uv"].items():
        ax.text(v[0] / MM, v[1] / MM, f"m{k}", ha="center", va="center", color="red")
    for c, ext, ang, h, npts in rows:
        ax.text(c[0], c[1] + 8, f"{h:.0f}", fontsize=8, ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("u (mm)")
    ax.set_ylabel("v (mm)")
    ax.set_title(f"{m.name}: sparse points above board, colour = height (mm)")
    fig.colorbar(s, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(a.out, dpi=130)
print("wrote", a.out)
