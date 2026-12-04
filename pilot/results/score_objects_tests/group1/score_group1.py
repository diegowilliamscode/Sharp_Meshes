"""Score held-out meshes of scene 1 (group1) and scene 2 (group2) as they land on the Nautilus PVC.

Each poll lists the PVC once (read-only `stat` through the sharp-meshes-sync pod), fetches every finished mesh not
scored yet, runs pilot/score_objects.py with that scene's layout, and rewrites the scene's summary.csv.
Finished = gs3d/timing.json exists (gs3d meshes) or the file size is unchanged since the previous poll (OpenMVS).
Passes come from pilot/heldout/dataset.json; each pass uses its own metric/ (fixed-pose chains share it).

  scene   results dir                                   runs     layout
  group1  pilot/results/score_objects_tests/group1/     runs_v2  layout_scene1.json   (unchanged from before)
  group2  pilot/results/score_objects_tests/group2/     runs     layout_scene2.json

  .venv/bin/python pilot/results/score_objects_tests/group1/score_group1.py            # one pass
  .venv/bin/python pilot/results/score_objects_tests/group1/score_group1.py --watch 5  # poll every 5 min
Event lines start with SCORED / FAILED / ERROR / HEARTBEAT / DONE.

Cluster dependencies: kubectl's current context reaches namespace ucsdarclab; a running pod named
sharp-meshes-sync mounts the PVC at /data and has sh, stat (GNU, -c), cat and tar.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

NS, POD = "ucsdarclab", "sharp-meshes-sync"
BASE = "/data/sharp_meshes/heldout_20261202"
T = Path("pilot/results/score_objects_tests")
SCENES = {  # runs_v2 = scorer 2026-12-03 sphere-shell; group1/runs/ = superseded first rule
    "group1": {"dir": T / "group1", "runs": "runs_v2", "layout": "layout_scene1.json"},
    "group2": {"dir": T / "group2", "runs": "runs", "layout": "layout_scene2.json"},
}
PY = ".venv/bin/python"
CHAINS = ["original", "gopro", "sidd", "rltv", "bm3d", "bm3d+rltv", "bm3d+gopro", "sidd+rltv", "sidd+gopro",
          "rltv+bm3d", "gopro+bm3d", "rltv+sidd", "gopro+sidd"]
MESHES = {"openmvs": "openmvs/scene_dense_mesh.ply", "gs3d_tsdf": "gs3d/mesh/fuse_post.ply",
          "gs3d_tsdf_opaque": "gs3d/mesh/fuse_opaque_post.ply"}
STATE = T / "group1" / "watch_state.json"  # shared by both scenes; keys are "<scene>/<run name>" for group2


def log(*a):
    print(time.strftime("%H:%M"), *a, flush=True)


def kexec(*cmd, timeout=600, **kw):
    return subprocess.run(["kubectl", "-n", NS, "exec", POD, "--", *cmd], capture_output=True, timeout=timeout, **kw)


def remote_listing(attempts=4):
    # stat on shell globs touches only these paths (a find over the PVC walks every restored frame, which can take
    # minutes on a cold cache and the API proxy resets idle exec streams). Retried: resets are frequent.
    globs = " ".join(f"{BASE}/{s}/*/{g}" for s in SCENES for g in
                     ("recon/*/openmvs/scene_dense_mesh.ply", "recon/*/gs3d/mesh/fuse*post.ply",
                      "recon/*/gs3d/timing.json", "metric/scale.json"))
    err = ""
    for i in range(attempts):
        try:
            r = kexec("sh", "-c", f"stat -c '%s %n' {globs} 2>/dev/null; echo END-OF-LISTING", timeout=180)
        except subprocess.TimeoutExpired:
            err = "listing timed out"
        else:
            text = r.stdout.decode()
            if text.rstrip().endswith("END-OF-LISTING"):  # a reset mid-stream would otherwise look like a short listing
                out = {}
                for line in text.splitlines()[:-1]:
                    size, path = line.split(" ", 1)
                    out[path] = int(size)
                return out
            err = r.stderr.decode()[-300:]
        time.sleep(20 * (i + 1))
    raise RuntimeError(f"listing failed {attempts}x: {err}")


def fetch(remote, local, size=None, attempts=3):
    """Copy one file through the sync pod; retried, and checked against the listed size when given."""
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    for i in range(attempts):
        with open(part, "wb") as fh:
            try:
                code = subprocess.run(["kubectl", "-n", NS, "exec", POD, "--", "cat", remote], stdout=fh,
                                      stderr=subprocess.DEVNULL, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                code = -1
        if code == 0 and (size is None or part.stat().st_size == size):
            part.rename(local)
            return
        time.sleep(20 * (i + 1))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"fetch failed {attempts}x: {remote}")


def fetch_metric(scene, pass_):
    m = SCENES[scene]["dir"] / "metric" / pass_
    if (m / "scale.json").exists():
        return m
    (m / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    fetch(f"{BASE}/{scene}/{pass_}/metric/scale.json", m / "scale.json.tmp")
    tar = subprocess.run(f"kubectl -n {NS} exec {POD} -- tar -C {BASE}/{scene}/{pass_}/metric/sparse/0 -cf - . | "
                         f"tar -xf - -C {m / 'sparse' / '0'}", shell=True, timeout=600)
    if tar.returncode != 0 or not any((m / "sparse" / "0").glob("images.*")):
        raise RuntimeError(f"sparse model fetch failed for {scene}/{pass_}")
    (m / "scale.json.tmp").rename(m / "scale.json")
    return m


def short(out):
    d = json.loads((out / "score_objects.json").read_text())
    parts = []
    for o in d["objects"]:
        m = o.get("metrics")
        parts.append(f"{o['name']} " + (f"CD {m['chamfer_mm']:.2f} F2 {m['fscore']['2.0']['fscore']:.2f}" if m
                                        else o["status"]))
    return "; ".join(parts)


def summary(scene):
    cfg = SCENES[scene]
    rows = []
    for f in sorted((cfg["dir"] / cfg["runs"]).glob("*/score_objects.json")):
        role, chain, backend = f.parent.name.split("__")
        d = json.loads(f.read_text())
        for o in d["objects"]:
            m, dim = o.get("metrics") or {}, o.get("dimensions") or {}
            fs = m.get("fscore", {})
            rows.append({"pass": role, "chain": chain, "backend": backend, "object": o["name"], "status": o["status"],
                         "chamfer_mm": m.get("chamfer_mm"), "recon_to_ref_mm": m.get("recon_to_ref_mean_mm"),
                         "ref_to_recon_mm": m.get("ref_to_recon_mean_mm"),
                         "f2": fs.get("2.0", {}).get("fscore"), "f5": fs.get("5.0", {}).get("fscore"),
                         "normal_consistency": m.get("normal_consistency"),
                         "floating_fraction": (m.get("floating") or {}).get("floating_area_fraction"),
                         "visible_fraction": m.get("reference_visible_fraction_above_contact"),
                         "diameter_mm": dim.get("diameter_mm"), "diameter_error_mm": dim.get("diameter_error_mm"),
                         "extents_mm": dim.get("extents_mm"), "extent_errors_mm": dim.get("errors_mm"),
                         "board_offset_mm": d["reconstructed_board"].get("offset_at_centre_mm"),
                         "board_rms_mm": d["reconstructed_board"].get("inlier_rms_mm")})
    if rows:
        with open(cfg["dir"] / "summary.csv", "w", newline="") as fh:  # regenerated from the runs dir every time
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def poll(prev_sizes, state):
    passes = [(p["scene"], p["pass"], p.get("role", p["pass"]))
              for p in json.loads(Path("pilot/heldout/dataset.json").read_text())["passes"] if p["scene"] in SCENES]
    listing = remote_listing()
    scored, failed, touched, expected, done = [], [], set(), 0, 0
    for scene, pass_, role in passes:
        cfg = SCENES[scene]
        runs = cfg["dir"] / cfg["runs"]
        for chain in CHAINS:
            for backend, rel in MESHES.items():
                expected += 1
                name = f"{role}__{chain}__{backend}"
                key = name if scene == "group1" else f"{scene}/{name}"
                out = runs / name
                if out.exists() or key in state["failed"]:
                    done += 1
                    continue
                root = f"{BASE}/{scene}/{pass_}"
                remote = f"{root}/recon/{chain}/{rel}"
                size = listing.get(remote)
                if not size:
                    continue
                finished = (f"{root}/recon/{chain}/gs3d/timing.json" in listing if backend.startswith("gs3d")
                            else prev_sizes.get(remote) == size)
                if not finished or f"{root}/metric/scale.json" not in listing:
                    continue
                try:
                    metric = fetch_metric(scene, pass_)
                    mesh = cfg["dir"] / "meshes" / pass_ / chain / rel
                    if not mesh.exists() or mesh.stat().st_size != size:
                        fetch(remote, mesh, size)
                    runs.mkdir(parents=True, exist_ok=True)
                    with open(runs / f"{name}.log", "w") as fh:
                        r = subprocess.run([PY, "pilot/score_objects.py", str(mesh), str(metric / "scale.json"),
                                            str(metric / "sparse" / "0"), str(cfg["dir"] / cfg["layout"]), str(out)],
                                           stdout=fh, stderr=subprocess.STDOUT, timeout=3600)
                    if r.returncode != 0:
                        raise RuntimeError(f"scorer exit {r.returncode}, see {runs / name}.log")
                    scored.append(f"{key}: {short(out)}")
                    touched.add(scene)
                    done += 1
                except Exception as exc:  # record and move on; never retried automatically
                    state["failed"][key] = str(exc)
                    failed.append(f"{key}: {exc}")
                    done += 1
    return listing, scored, failed, touched, expected, done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", type=float, default=0, help="poll interval in minutes (0 = one pass)")
    ap.add_argument("--max-hours", type=float, default=20)
    ap.add_argument("--heartbeat-hours", type=float, default=2)
    args = ap.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"failed": {}}
    prev, start, last_beat, errors = {}, time.time(), time.time(), 0
    while True:
        try:
            prev, scored, failed, touched, expected, done = poll(prev, state)
            errors = 0
            tmp = STATE.with_name(STATE.name + ".tmp")
            tmp.write_text(json.dumps(state, indent=1))
            tmp.replace(STATE)
            for scene in touched:
                summary(scene)
            for s in scored:
                log("SCORED", s)
            for f in failed:
                log("FAILED", f)
            if done >= expected:
                log(f"DONE all {expected} meshes handled ({len(state['failed'])} failed); summary.csv written")
                return
            if not args.watch:
                log(f"pass finished: {done}/{expected} handled")
                return
            if time.time() - last_beat > args.heartbeat_hours * 3600:
                log(f"HEARTBEAT {done}/{expected} handled, still polling")
                last_beat = time.time()
        except Exception as exc:
            errors += 1
            if errors in (1, 3, 10) or not args.watch:
                log(f"ERROR poll failed {errors}x: {exc}")
            if not args.watch:
                return
        if time.time() - start > args.max_hours * 3600:
            log(f"DONE stopped after {args.max_hours} h; rerun to continue")
            return
        time.sleep(args.watch * 60)


if __name__ == "__main__":
    main()
