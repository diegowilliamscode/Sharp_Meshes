"""Held-out scene comparison from summary.csv: writes report_<scene>.md and report_<scene>.png in the scene dir.

  .venv/bin/python pilot/results/score_objects_tests/group1/report_group1.py                       # scene 1
  .venv/bin/python pilot/results/score_objects_tests/group1/report_group1.py pilot/results/score_objects_tests/group2
Re-runnable; regenerates both files from whatever has been scored so far. Objects come from the scene's layout.
"""
import ast
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

G = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
SCENE = G.name
LAYOUT = sorted(G.glob("layout_scene*.json"))[0]
BACKENDS = ["openmvs", "gs3d_tsdf", "gs3d_tsdf_opaque"]
PASS_ORDER = ["T02", "T04", "T08", "T16", "T30", "ref", "dim"]


def num(x):
    return float(x) if x not in ("", None) else np.nan


def dim_error(row):
    """Mean absolute dimension error (mm): sphere diameter error, or mean |extent error| for boxes."""
    if row["diameter_error_mm"]:
        return abs(float(row["diameter_error_mm"]))
    if row["extent_errors_mm"]:
        errs = [e for e in ast.literal_eval(row["extent_errors_mm"]) if e is not None]
        return float(np.mean(np.abs(errs))) if errs else np.nan
    return np.nan


rows = list(csv.DictReader(open(G / "summary.csv")))
layout = json.loads(LAYOUT.read_text())
OBJECTS = [o["name"] for o in layout["objects"]]
passes = sorted({r["pass"] for r in rows}, key=lambda p: (PASS_ORDER.index(p) if p in PASS_ORDER else 99, p))
chains = sorted({r["chain"] for r in rows}, key=lambda c: (c != "original", c.count("+"), c))

mesh = defaultdict(dict)  # (pass, chain, backend) -> object -> row
for r in rows:
    mesh[(r["pass"], r["chain"], r["backend"])][r["object"]] = r


def agg(key, field, fn=np.nanmean):
    vals = [num(o[field]) if field != "dim" else dim_error(o) for o in mesh[key].values() if o["status"].startswith("detected")]
    return fn(vals) if vals else np.nan


lines = [f"# {SCENE}: object accuracy by pass, restoration chain and mesher", "",
         f"Meshes scored: {len(mesh)}; object rows: {len(rows)}; "
         f"not detected: {sum(1 for r in rows if not r['status'].startswith('detected'))}.",
         "Chamfer = symmetric unsquared, mm (lower is better); F@2 = F-score at 2 mm; dim = mean |dimension error| in mm "
         "against nominal web sizes (" + ", ".join(f"{o['name']} {o['reference'].get('diameter_mm', o['reference'].get('dims_mm', o['reference'].get('path')))}"
                                             for o in layout["objects"]) + "). Averages are over the " + str(len(OBJECTS)) + " objects.", ""]
for backend in BACKENDS:
    keys = [k for k in mesh if k[2] == backend]
    if not keys:
        continue
    lines += [f"## {backend}", "", "Mean Chamfer (mm) / F@2 / dim error (mm):", "",
              "| chain | " + " | ".join(passes) + " |", "|---|" + "---|" * len(passes)]
    for chain in chains:
        cells = []
        for p in passes:
            k = (p, chain, backend)
            cells.append(f"{agg(k, 'chamfer_mm'):.2f} / {agg(k, 'f2'):.2f} / {agg(k, 'dim'):.2f}" if k in mesh else "")
        if any(cells):
            lines.append(f"| {chain} | " + " | ".join(cells) + " |")
    lines.append("")
lines += ["## Per object, mean over everything scored", "", "| backend | object | n | Chamfer | F@2 | NC | dim error |",
          "|---|---|---|---|---|---|---|"]
for backend in BACKENDS:
    for obj in OBJECTS:
        rs = [r for r in rows if r["backend"] == backend and r["object"] == obj and r["status"].startswith("detected")]
        if rs:
            lines.append(f"| {backend} | {obj} | {len(rs)} | {np.mean([num(r['chamfer_mm']) for r in rs]):.2f} | "
                         f"{np.mean([num(r['f2']) for r in rs]):.2f} | {np.mean([num(r['normal_consistency']) for r in rs]):.2f} | "
                         f"{np.nanmean([dim_error(r) for r in rs]):.2f} |")
lines += ["", "Reconstructed-board offset above the marker plane (mm), mean per backend: " +
          ", ".join(f"{b} {np.mean([num(r['board_offset_mm']) for r in rows if r['backend'] == b]):+.2f}"
                    for b in BACKENDS if any(r['backend'] == b for r in rows)), ""]
(G / f"report_{SCENE}.md").write_text("\n".join(lines) + "\n")

# heatmap: mean Chamfer per chain x pass, one panel per backend, fixed colour scale
present = [b for b in BACKENDS if any(k[2] == b for k in mesh)]
fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 0.45 * len(chains) + 1.8), squeeze=False,
                         constrained_layout=True)
for ax, backend in zip(axes[0], present):
    M = np.array([[agg((p, c, backend), "chamfer_mm") if (p, c, backend) in mesh else np.nan for p in passes] for c in chains])
    im = ax.imshow(M, cmap="viridis_r", vmin=0, vmax=3, aspect="auto")
    for i in range(len(chains)):
        for j in range(len(passes)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 1.5 else "black")
    ax.set_xticks(range(len(passes)), passes)
    ax.set_yticks(range(len(chains)), chains, fontsize=8)
    ax.set_title(f"{backend}: mean Chamfer (mm)", fontsize=10)
fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=f"mean Chamfer over {len(OBJECTS)} objects (mm)")
fig.savefig(G / f"report_{SCENE}.png", dpi=140)
print(f"wrote {G / f'report_{SCENE}.md'} and report_{SCENE}.png ({len(mesh)} meshes)")
