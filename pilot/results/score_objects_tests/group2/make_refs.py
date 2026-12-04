"""Reference meshes for scene 2 objects that are not plain primitives. Writes refs/<name>.ply (mm, +z up, resting on
z=0, footprint centred). Refuses to overwrite.

  .venv/bin/python pilot/results/score_objects_tests/group2/make_refs.py

bic_j26_lighter.ply: BIC Maxi J26 body as a vertical prism, published 82 mm tall x 25 mm wide x 15 mm deep
  (bicgraphic.com J26 listing). Cross-section is a superellipse |x/12.5|^2.5 + |y/7.5|^2.5 = 1, an approximation of
  the rounded body. The metal hood and the button are not modelled (they sit inside the 82 mm envelope's top ~12 mm).
"""
from pathlib import Path

import numpy as np
import trimesh

out = Path(__file__).resolve().parent / "refs"
out.mkdir(exist_ok=True)
target = out / "bic_j26_lighter.ply"
if target.exists():
    raise SystemExit(f"refusing to overwrite {target}")
a, b, n, height = 12.5, 7.5, 2.5, 82.0
t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
x = a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / n)
y = b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / n)
ring = np.column_stack([x, y])
pts = np.vstack([np.column_stack([ring, np.zeros(len(ring))]), np.column_stack([ring, np.full(len(ring), height)])])
mesh = trimesh.convex.convex_hull(pts)  # the section is convex, so the hull is exactly the prism
assert mesh.is_watertight
mesh.export(target)
print(target, "extents mm", np.round(mesh.extents, 2), "faces", len(mesh.faces))
