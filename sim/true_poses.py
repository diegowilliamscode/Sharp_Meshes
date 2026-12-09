"""True-object poses per pass, from the scorer's reference fits, for the grasp transfer test.

pilot/score_objects.py fits each known shape (cylinder, box, sphere, lighter model) to every reconstruction and
stores T_board_from_model (yaw + in-plane translation, resting on the board). A single fit inherits that mesh's
errors (an OpenMVS lighter fit shifts ~4 mm toward its surviving side), so the pose used as truth for a pass is the
consensus over every scored run of that pass: all restoration chains and all three backends (OpenMVS, 3DGS-TSDF,
3DGS-TSDF opaque). Translation: per-axis median. Yaw: mean direction modulo the shape's symmetry period. The spread
over runs is written alongside as the pose uncertainty. The board frame is fixed by the printed markers, so the
pose is independent of the particular mesh a grasp is planned on.

  .venv/bin/python sim/true_poses.py <runs_dir> <layout.json> <out.json> [--pass-map T08=8ms_run2,ref=4ms_400_slow]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PASS_DIRS = {"ref": "4ms_400_long", "dim": "dim_8ms_1600"}  # run-name pass -> data folder name (scene 2 default)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("layout", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pass-map", default=None,
                    help="run-name pass -> data folder, e.g. T08=8ms_run2,ref=4ms_400_slow,dim=dim_8ms_1600 (scene 1)")
    args = ap.parse_args()
    pass_dirs = dict(x.split("=") for x in args.pass_map.split(",")) if args.pass_map else PASS_DIRS
    layout = json.loads(args.layout.read_text())
    period = {}
    for o in layout["objects"]:
        r = o["reference"]
        square = r["type"] == "box" and abs(r["dims_mm"][0] - r["dims_mm"][1]) < 1e-6  # cube or square prism: 90 deg
        period[o["name"]] = (None if r["type"] in ("sphere", "cylinder") else
                             float(r.get("yaw_symmetry_deg", (90.0 if square else 180.0) if r["type"] == "box" else 360.0)))
    fits = defaultdict(list)
    for f in sorted(args.runs.glob("*/score_objects.json")):
        run = f.parent.name
        if "superseded" in run:
            continue
        pss, chain, backend = run.split("__")
        for o in json.loads(f.read_text())["objects"]:
            if o.get("status") != "detected":
                continue
            T = np.array(o["alignment"]["T_board_from_model"])
            fits[(pss, o["name"])].append({"run": run, "backend": backend, "chain": chain, "t": T[:2, 3],
                                           "yaw_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))})
    out = {"source": str(args.runs), "method": __doc__.split("\n\n")[1].replace("\n", " "), "passes": {}}
    for (pss, name), fl in sorted(fits.items()):
        t = np.array([x["t"] for x in fl])
        tm = np.median(t, axis=0)
        P = period[name]
        if P is None:
            yaw, yaw_dev = 0.0, None
        else:
            ang = np.radians([x["yaw_deg"] for x in fl]) * 360.0 / P
            m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
            yaw = float(np.degrees(m) * P / 360.0) % P
            dev = (np.array([x["yaw_deg"] for x in fl]) - yaw + P / 2) % P - P / 2
            yaw_dev = float(np.max(np.abs(dev)))
        rec = {"xy_m": tm.tolist(), "yaw_deg": yaw, "yaw_period_deg": P, "n_fits": len(fl),
               "max_xy_dev_mm": float(np.max(np.linalg.norm(t - tm, axis=1)) * 1000),
               "median_xy_dev_mm": float(np.median(np.linalg.norm(t - tm, axis=1)) * 1000),
               "max_yaw_dev_deg": yaw_dev, "reference": next(o["reference"] for o in layout["objects"] if o["name"] == name)}
        out["passes"].setdefault(pass_dirs.get(pss, pss), {})[name] = rec
        print(f"{pss:4s} {name:14s} n={len(fl):2d} xy=({tm[0] * 1000:6.1f},{tm[1] * 1000:6.1f}) mm  "
              f"spread med/max {rec['median_xy_dev_mm']:.1f}/{rec['max_xy_dev_mm']:.1f} mm  yaw {yaw:6.1f}"
              + (f" (max dev {yaw_dev:.1f})" if yaw_dev is not None else ""))
    out["layout_dir"] = str(args.layout.resolve().parent)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
