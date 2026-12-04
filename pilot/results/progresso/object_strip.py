"""Render the Progresso board error maps (object masked) as one 1x5 strip for the slide.
Reuses pilot/object_on_board.score() with its defaults and captures the scatter data."""
import sys, tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

sys.path.insert(0, "/Users/diegowilliams/Sharp_Meshes/pilot")
import object_on_board as oob

R = Path("/Users/diegowilliams/Sharp_Meshes/pilot/results/progresso")
passes = [("ref", "Bright ref · 5 ms"), ("dim_T05", "Dim · 5 ms"), ("dim_T08", "Dim · 8.3 ms"),
          ("dim_T17", "Dim · 16.7 ms"), ("dim_T25", "Dim · 25 ms")]
captured = []
orig_save = Figure.savefig
def grab(self, *a, **k):
    captured.append(self)
Figure.savefig = grab

data = []
tmp = Path(tempfile.mkdtemp(dir=sys.argv[1]))
for role, label in passes:
    oob.score(R / role / "openmvs/scene_dense_mesh.ply", R / role / "metric/scale.json", R / role / "metric/sparse/0",
              tmp / role, "cylinder", 20.0, 8.0, 10.0, 5.0, 2_000_000, 1234)
    ax = captured[-1].axes[0]
    sc = ax.collections[0]
    lines = [l.get_xydata() for l in ax.lines]
    title = ax.get_title()
    rms = title.split("board RMS ")[1].split(" mm")[0]
    data.append((label, sc.get_offsets().copy(), sc.get_array().copy(), lines, rms))
    plt.close(captured[-1])
Figure.savefig = orig_save

plt.rcParams.update({"font.family": "sans-serif", "font.size": 15})
fig, axes = plt.subplots(1, 6, figsize=(16.64, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 0.06]}, dpi=200)
for ax, (label, xy, c, lines, rms) in zip(axes, data):
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=c, s=0.6, cmap="coolwarm", vmin=-5, vmax=5, rasterized=True, linewidths=0)
    for l in lines:
        ax.plot(l[:, 0], l[:, 1], "k-" if len(l) < 50 else "k--", lw=0.8)
    ax.set_aspect("equal"); ax.set_xlim(-112, 112); ax.set_ylim(-112, 112); ax.axis("off")
    ax.set_title(f"{label}\nboard RMS {rms} mm", fontsize=15, color="#15191F")
cb = fig.colorbar(sc, cax=axes[5])
cb.set_label("mm from board plane", fontsize=13); cb.ax.tick_params(labelsize=12)
fig.subplots_adjust(left=0.005, right=0.955, top=0.80, bottom=0.02, wspace=0.04)
out = Path(sys.argv[1]) / "object_maps_strip.png"
fig.savefig(out, facecolor="white")
print(out)
