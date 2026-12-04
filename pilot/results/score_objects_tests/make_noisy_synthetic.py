"""TSDF-like variant of the synthetic scene: board raised 5 mm with smooth bumps (~4 mm RMS) and a floater
sheet 230 mm above the board. Usage: make_noisy_synthetic.py <synthetic_inputs> <out_dir>"""
import shutil, sys
from pathlib import Path
import numpy as np, trimesh
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
Rwb = Rotation.from_euler("xyz", [23, -41, 76], degrees=True).as_matrix(); twb = np.array([0.31, -0.12, 1.7])
m = trimesh.load(src / "scene.ply", force="mesh", process=False)
vb = (m.vertices - twb) @ Rwb  # board frame
n = 91  # board grid: 4 mm lattice over +-180 mm in z=0 (make_synthetic.py)
gi = np.round((vb[:, :2] + 0.18) / 0.004)
board = (np.abs(vb[:, 2]) < 1e-7) & np.all(np.abs(gi * 0.004 - 0.18 - vb[:, :2]) < 1e-7, axis=1) & np.all((gi >= 0) & (gi < n), axis=1)
rng = np.random.default_rng(3)
field = gaussian_filter(rng.normal(size=(n, n)), 2.0)
field *= 0.004 / field.std()
gi = gi[board].astype(int)
vb[board, 2] += 0.005 + field[gi[:, 0], gi[:, 1]]
print("board vertices", board.sum())
# floater sheet 230 mm up with random holes
g = np.linspace(-0.15, 0.15, 61); gx, gy = np.meshgrid(g, g, indexing="ij")
V = np.column_stack([gx.ravel(), gy.ravel(), 0.23 + 0.003 * rng.normal(size=gx.size)])
idx = np.arange(V.shape[0]).reshape(61, 61)
a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
F = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
F = F[rng.random(len(F)) < 0.7]
mesh = trimesh.util.concatenate([trimesh.Trimesh(vb, m.faces, process=False), trimesh.Trimesh(V, F, process=False)])
mesh.vertices = mesh.vertices @ Rwb.T + twb
mesh.export(out / "scene_noisy.ply")
print("ok", len(mesh.faces))
