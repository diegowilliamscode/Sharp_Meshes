"""Grasp transfer test: plan on a reconstruction, execute on the true objects.

For one reconstructed mesh (a pass x restoration chain): segment it (segment_objects.py), plan a top-down grasp on
every reconstructed object (grasp_sim.plan, which sees only the reconstruction), then execute that grasp in a
MuJoCo scene of the TRUE objects: exact primitives / the reference mesh at the pass's consensus pose
(true_poses.py). Control: the same planner run on the true objects themselves, executed on the true objects.

Each (plan source, object) is evaluated at friction x1 and x0.5 of the estimated values; at each, the lowest grip
force per finger that still lifts and holds the object is found by bisection over FORCE_LEVELS (assumes success is
monotone in force). Nominal = 10 N, friction x1. Also recorded: the plan's geometric errors against the truth
(centre offset along / across the closing direction, width error at the pad height, top-height error) and the
same plan executed on the reconstruction itself (what the planner "expects").

  python sim/transfer.py <tasks.json> <index>     # one task; writes <task.out>/transfer.json, refuses to overwrite
Task fields: pass, chain, mesh, scale_json, model, layout, true_poses, properties, out.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_sim as gs  # noqa: E402

FORCE_LEVELS = [10.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.25]
FRICTION_SCALES = [1.0, 0.5]


def min_force(model, data, base_fr, i, objs, pl, fs):
    trials = {}

    def ok(k):
        if k not in trials:
            gs.set_conditions(model, base_fr, FORCE_LEVELS[k], fs)
            trials[k] = gs.run_episode(model, data, i, objs, pl)
        return trials[k]["success"]

    if not ok(0):
        lowest = None
    else:  # largest k with success, assuming monotone: invariant ok(lo), not ok(hi) (hi = len means none fail)
        lo, hi = 0, len(FORCE_LEVELS)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        lowest = FORCE_LEVELS[lo]
    gs.set_conditions(model, base_fr)
    return {"min_force_N": lowest, "nominal": trials[0] if fs == 1.0 else None,
            "trials": {str(FORCE_LEVELS[k]): {"success": t["success"], "rise_mm": round(t["rise_m"] * 1000, 1),
                                              "hold_offset_mm": round(t["max_hold_offset_m"] * 1000, 1),
                                              "neighbour_moved_mm": round(t["max_neighbour_displacement_m"] * 1000, 1)}
                       for k, t in sorted(trials.items())}}


def run(task):
    t0 = time.time()
    out = Path(task["out"])
    result_path = out / "transfer.json"
    if result_path.exists():
        print(f"{result_path} exists; skipping")
        return
    assets = out / "assets"
    if not (assets / "objects.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        if assets.exists():
            raise SystemExit(f"{assets} exists without objects.json (interrupted segmentation); move it aside first")
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "segment_objects.py"), task["mesh"],
               task["scale_json"], task["model"], str(assets), "--layout", task["layout"]]
        with open(out / "segment.log", "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    t_seg = time.time() - t0
    props = json.loads(Path(task["properties"]).read_text())
    poses_all = json.loads(Path(task["true_poses"]).read_text())
    poses = poses_all["passes"][task["pass"]]
    layout_dir = Path(task["layout"]).resolve().parent

    recon = gs.recon_objects(assets, props)
    truth = gs.truth_objects(poses, props, layout_dir, out / "truth")
    t_model, t_data, t_fr = gs.make_model(truth)
    r_model, r_data, _ = gs.make_model(recon) if recon else (None, None, None)
    rec_by = {o["name"]: (j, o) for j, o in enumerate(recon)}

    results = {}
    for i, t in enumerate(truth):
        n = t["name"]
        pl_t = gs.plan(t, [x for j, x in enumerate(truth) if j != i])
        entry = {"true_pose": {k: t["pose"][k] for k in ("xy_m", "yaw_deg", "n_fits", "max_xy_dev_mm", "max_yaw_dev_deg")},
                 "plan_truth": gs.plan_summary(pl_t), "on_truth": {}}
        plans = {"truth": pl_t}
        if n not in rec_by:
            entry["segmented"] = False
        else:
            j, r = rec_by[n]
            pl_r = gs.plan(r, [x for k, x in enumerate(recon) if k != j])
            plans["recon"] = pl_r
            entry["segmented"] = True
            entry["plan_recon"] = gs.plan_summary(pl_r)
            d = np.array([np.cos(pl_r["yaw"]), np.sin(pl_r["yaw"])])
            nrm = np.array([-d[1], d[0]])
            off = np.asarray(pl_r["centre_xy"]) - np.asarray(t["pose"]["xy_m"])
            true_w = gs.slice_width(t["plan_points"], pl_r["z_g"], d)
            entry["plan_error"] = {
                "centre_along_closing_mm": float(off @ d * 1000), "centre_across_closing_mm": float(off @ nrm * 1000),
                "true_width_along_planned_direction_mm": None if true_w is None else true_w * 1000,
                "width_error_mm": None if true_w is None else (pl_r["width_m"] - true_w) * 1000,
                "top_error_mm": (pl_r["top"] - pl_t["top"]) * 1000,
                "closing_yaw_vs_truth_plan_deg": float((np.degrees(pl_r["yaw"] - pl_t["yaw"]) + 90) % 180 - 90)}
            if pl_r["feasible"]:
                gs.set_conditions(r_model, r_model.pair_friction.copy())
                self_ep = gs.run_episode(r_model, r_data, j, recon, pl_r)
                entry["recon_plan_on_recon_nominal"] = {"success": self_ep["success"],
                                                        "rise_mm": round(self_ep["rise_m"] * 1000, 1)}
        for src, pl in plans.items():
            entry["on_truth"][src] = {}
            for fs in FRICTION_SCALES:
                key = f"friction_x{fs:g}"
                if not pl["feasible"]:
                    entry["on_truth"][src][key] = {"min_force_N": None, "infeasible": True}
                    continue
                entry["on_truth"][src][key] = min_force(t_model, t_data, t_fr, i, truth, pl, fs)
        results[n] = entry
        ot = entry["on_truth"]
        fmt = lambda s, k: ("-" if s not in ot else str(ot[s][k].get("min_force_N")))  # noqa: E731
        print(f"{task['pass']:13s} {task['chain']:10s} {n:14s} "
              f"recon->truth Fmin {fmt('recon', 'friction_x1'):>5s} / {fmt('recon', 'friction_x0.5'):>5s} N   "
              f"truth->truth {fmt('truth', 'friction_x1'):>5s} / {fmt('truth', 'friction_x0.5'):>5s} N   "
              + (f"width err {entry['plan_error']['width_error_mm']:+5.1f} mm  centre "
                 f"{entry['plan_error']['centre_along_closing_mm']:+5.1f}/{entry['plan_error']['centre_across_closing_mm']:+5.1f} mm"
                 if entry.get("plan_error") and entry["plan_error"]["width_error_mm"] is not None else "not segmented"))
    result_path.write_text(json.dumps({
        "task": task, "force_levels_N": FORCE_LEVELS, "friction_scales": FRICTION_SCALES,
        "success_rule": "rise >= 70 mm and horizontal drift from the gripper axis <= 20 mm during a 2 s hold",
        "properties_source": props.get("source"), "true_pose_method": poses_all.get("method"),
        "timing_s": {"segment": t_seg, "total": time.time() - t0}, "objects": results}, indent=1))
    print(f"wrote {result_path} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    tasks = json.loads(Path(sys.argv[1]).read_text())
    run(tasks[int(sys.argv[2])])
