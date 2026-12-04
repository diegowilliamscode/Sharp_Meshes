"""Build a synthetic scene for pilot/score_objects.py: board plane + primitives at known poses, fake scale.json,
fake COLMAP text model, layout.json. Usage: make_synthetic.py <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
MM = 1e-3
rng = np.random.default_rng(7)

# world <- board transform (random)
Rwb = Rotation.from_euler("xyz", [23, -41, 76], degrees=True).as_matrix()
twb = np.array([0.31, -0.12, 1.7])


def W(p):
    return p @ Rwb.T + twb


def place(mesh, yaw_deg, uv_mm, z=0.0):
    m = mesh.copy()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = [uv_mm[0] * MM, uv_mm[1] * MM, z]
    m.apply_transform(T)
    return m


# board: 360 mm square grid in z=0
n = 90
g = np.linspace(-0.18, 0.18, n + 1)
gx, gy = np.meshgrid(g, g, indexing="ij")
V = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
idx = np.arange(V.shape[0]).reshape(n + 1, n + 1)
a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
F = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
board = trimesh.Trimesh(V, F, process=False)

parts = [board]
truth = {}
sphere = trimesh.creation.icosphere(subdivisions=6, radius=42.67 / 2 * MM)
sphere.apply_translation([0, 0, 42.67 / 2 * MM])
parts.append(place(sphere, 0, (-70, 60))); truth["golf_ball"] = {"uv_mm": (-70, 60)}
cube = trimesh.creation.box(extents=[40 * MM, 40 * MM, 40 * MM]); cube.apply_translation([0, 0, 20 * MM])
parts.append(place(cube, 20, (60, 65))); truth["cube"] = {"uv_mm": (60, 65), "yaw": 20}
box = trimesh.creation.box(extents=[30 * MM, 70 * MM, 25 * MM]); box.apply_translation([0, 0, 12.5 * MM])
parts.append(place(box, 37, (60, -55))); truth["box"] = {"uv_mm": (60, -55), "yaw": 37}
cyl = trimesh.creation.cylinder(radius=20 * MM, height=60 * MM, sections=512); cyl.apply_translation([0, 0, 30 * MM])
parts.append(place(cyl, 0, (-65, -60))); truth["can"] = {"uv_mm": (-65, -60)}
lcyl = trimesh.creation.cylinder(radius=10 * MM, height=60 * MM, sections=512)
lcyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])); lcyl.apply_translation([0, 0, 10 * MM])
parts.append(place(lcyl, 70, (-10, -75))); truth["lying_cyl"] = {"uv_mm": (-10, -75), "yaw": 70}
die = trimesh.creation.box(extents=[16 * MM] * 3); die.apply_translation([0, 0, 8 * MM])
parts.append(place(die, 11, (-15, 75))); truth["die"] = {"uv_mm": (-15, 75), "yaw": 11}
# asymmetric prism, CAD file in mm with +y up
base = np.array([[0, 0], [60, 0], [10, 30]], float)
base -= (base.min(0) + base.max(0)) / 2
prism_pts = np.vstack([np.column_stack([base, np.zeros(3)]), np.column_stack([base, np.full(3, 25.0)])])
prism = trimesh.convex.convex_hull(prism_pts)  # mm, z up
cad = prism.copy()
cad.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [0, 1, 0]))  # file has +y up
cad.export(out / "prism_mm_yup.ply")
pm = prism.copy(); pm.apply_scale(MM)
parts.append(place(pm, 123, (5, 5))); truth["prism"] = {"uv_mm": (5, 5), "yaw": 123}

scene = trimesh.util.concatenate([p for p in parts])
scene.vertices = W(scene.vertices)
scene.export(out / "scene.ply")

# markers: 42 mm, centres (+-67, +-67): id0 (-,-), id1 (-,+), id2 (+,-), id3 (+,+)
s = 21 * MM
corners = {}
for k, (cu, cv) in enumerate([(-67, -67), (-67, 67), (67, -67), (67, 67)]):
    c = np.array([cu * MM, cv * MM, 0])
    sq = c + np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    corners[str(k)] = W(sq).tolist()
(out / "scale.json").write_text(json.dumps({"marker_corners_m": corners}, indent=1))

# cameras: two rings looking at the board centre
sparse = out / "sparse" / "0"
sparse.mkdir(parents=True)
fx = 700.0
(sparse / "cameras.txt").write_text(f"1 PINHOLE 960 720 {fx} {fx} 480 360\n")
lines = []
k = 1
for elev_r, height, count in [(0.30, 0.25, 12), (0.15, 0.40, 8)]:
    for i in range(count):
        ang = 2 * np.pi * i / count + 0.2
        C = np.array([elev_r * np.cos(ang), elev_r * np.sin(ang), height])
        z = -C / np.linalg.norm(C)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Rcb = np.stack([x, y, z])  # cam <- board
        Rcw = Rcb @ Rwb.T
        Cw = W(C)
        t = -Rcw @ Cw
        q = Rotation.from_matrix(Rcw).as_quat()  # x y z w
        lines.append(f"{k} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} 1 img{k:03d}.png\n\n")
        k += 1
(sparse / "images.txt").write_text("".join(lines))
(sparse / "points3D.txt").write_text("")

jitter = lambda uv: [uv[0] + 6, uv[1] - 4]  # rough hand-measured positions
layout = {"match_radius_mm": 40, "objects": [
    {"name": "golf_ball", "uv_mm": jitter(truth["golf_ball"]["uv_mm"]), "reference": {"type": "sphere", "diameter_mm": 42.67}},
    {"name": "cube", "near_marker": 3, "reference": {"type": "box", "dims_mm": [40, 40, 40]}},
    {"name": "box", "uv_mm": jitter(truth["box"]["uv_mm"]), "reference": {"type": "box", "dims_mm": [30, 70, 25]}},
    {"name": "can", "uv_mm": jitter(truth["can"]["uv_mm"]), "reference": {"type": "cylinder", "diameter_mm": 40, "height_mm": 60}},
    {"name": "lying_cyl", "uv_mm": jitter(truth["lying_cyl"]["uv_mm"]),
     "reference": {"type": "cylinder", "diameter_mm": 20, "height_mm": 60, "lying": True}},
    {"name": "die", "uv_mm": jitter(truth["die"]["uv_mm"]), "reference": {"type": "box", "dims_mm": [16, 16, 16]}},
    {"name": "prism", "uv_mm": jitter(truth["prism"]["uv_mm"]),
     "reference": {"type": "mesh", "path": "prism_mm_yup.ply", "units": "mm", "up_axis": "+y"}},
    {"name": "missing_object", "uv_mm": [-120, 0], "reference": {"type": "sphere", "diameter_mm": 73}},
]}
(out / "layout.json").write_text(json.dumps(layout, indent=1))
(out / "truth.json").write_text(json.dumps(truth, indent=1))
print("ok", len(scene.faces))
