"""Summarise grasp-transfer results (sim/transfer.py) into a CSV and a markdown report.

  .venv/bin/python sim/summarise_transfer.py <results_dir> <out_prefix>
<results_dir>/<pass>__<chain>/transfer.json  ->  <out_prefix>.csv, <out_prefix>.md

Penalty = min grip force when the grasp is planned on the reconstruction minus when it is planned on the true
object, both executed on the true object (same friction). A grasp that fails at the 10 N maximum has no minimum
force; it counts as a failure.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PASS_ORDER = ["T02", "T04", "T08", "T16", "T30", "dim_8ms_1600", "4ms_400_long"]
DISTURB_MM = 10.0  # a neighbour displaced more than this during a nominal grasp counts as disturbed
CHAIN_ORDER = ["original", "bm3d", "gopro", "rltv", "sidd", "rltv+sidd", "sidd+rltv"]


def fnum(x, fmt="{:.2f}"):
    return "–" if x is None else fmt.format(x)


def main():
    root, prefix = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for f in sorted(root.glob("*/transfer.json")):
        d = json.loads(f.read_text())
        t = d["task"]
        for name, e in d["objects"].items():
            ot = e["on_truth"]
            row = {"pass": t["pass"], "chain": t["chain"], "object": name, "segmented": e["segmented"]}
            for src in ("recon", "truth"):
                for fs in ("1", "0.5"):
                    r = ot.get(src, {}).get(f"friction_x{fs}")
                    row[f"{src}_fmin_mu{fs}"] = None if r is None else r.get("min_force_N")
            nom = ot.get("recon", {}).get("friction_x1", {}).get("nominal")
            row["transfer_success_nominal"] = bool(nom and nom["success"])
            tn = ot["truth"]["friction_x1"].get("nominal")
            row["control_success_nominal"] = bool(tn and tn["success"])
            row["recon_self_success"] = (e.get("recon_plan_on_recon_nominal") or {}).get("success")
            pe = e.get("plan_error") or {}
            for k in ("width_error_mm", "centre_along_closing_mm", "centre_across_closing_mm", "top_error_mm",
                      "closing_yaw_vs_truth_plan_deg"):
                row[k] = pe.get(k)
            for k, ep in (("neighbour_moved_mm", nom), ("control_neighbour_moved_mm", tn)):
                m = (ep or {}).get("max_neighbour_displacement_m")
                row[k] = None if m is None else m * 1000
            for fs in ("1", "0.5"):
                a, b = row[f"recon_fmin_mu{fs}"], row[f"truth_fmin_mu{fs}"]
                row[f"penalty_N_mu{fs}"] = None if a is None or b is None else a - b
            rows.append(row)
    if not rows:
        raise SystemExit(f"no transfer.json under {root}")
    rows.sort(key=lambda r: (PASS_ORDER.index(r["pass"]) if r["pass"] in PASS_ORDER else 99,
                             CHAIN_ORDER.index(r["chain"]) if r["chain"] in CHAIN_ORDER else 99, r["object"]))
    with open(prefix.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    meshes = sorted({(r["pass"], r["chain"]) for r in rows})
    L = [f"# Grasp transfer, scene 2 ({len(meshes)} OpenMVS meshes, {len(rows)} object grasps)", "",
         "Grasp planned on the reconstruction, executed on the true object (exact shape at the consensus pose). "
         "Control: planned on the true object. Min force = lowest grip force per finger (N) that lifts 10 cm and "
         "holds 2 s; μ×1 = estimated friction, μ×0.5 = half of it. Nominal = 10 N, μ×1. "
         f"Neighbour moved: largest displacement of any other object during the nominal grasp.", ""]
    L += ["## Per object", "",
          "| object | transfer success (nominal) | control success | min force recon-plan μ×1 / μ×0.5 (median) | "
          "control μ×1 / μ×0.5 | median width error mm | median centre offset mm | worst width error mm | "
          f"neighbour moved > {DISTURB_MM:g} mm (recon plan / control) |",
          "|---|---|---|---|---|---|---|---|---|"]
    by_obj = defaultdict(list)
    for r in rows:
        by_obj[r["object"]].append(r)

    def med(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    for n, rs in sorted(by_obj.items()):
        succ = sum(r["transfer_success_nominal"] for r in rs)
        ctrl = sum(r["control_success_nominal"] for r in rs)
        offs = [None if r["centre_along_closing_mm"] is None else float(np.hypot(r["centre_along_closing_mm"],
                                                                                 r["centre_across_closing_mm"])) for r in rs]
        we = [r["width_error_mm"] for r in rs if r["width_error_mm"] is not None]
        worst = max(we, key=abs) if we else None
        L.append(f"| {n} | {succ}/{len(rs)} | {ctrl}/{len(rs)} | {fnum(med([r['recon_fmin_mu1'] for r in rs]))} / "
                 f"{fnum(med([r['recon_fmin_mu0.5'] for r in rs]))} | {fnum(med([r['truth_fmin_mu1'] for r in rs]))} / "
                 f"{fnum(med([r['truth_fmin_mu0.5'] for r in rs]))} | {fnum(med(we), '{:+.1f}')} | "
                 f"{fnum(med(offs), '{:.1f}')} | {fnum(worst, '{:+.1f}')} | "
                 f"{sum((r['neighbour_moved_mm'] or 0) > DISTURB_MM for r in rs)} / "
                 f"{sum((r['control_neighbour_moved_mm'] or 0) > DISTURB_MM for r in rs)} |")
    L += ["", "## Per mesh: min grip force when planned on the reconstruction, μ×0.5 (control in brackets)", "",
          "| pass | chain | " + " | ".join(sorted(by_obj)) + " |", "|---|---|" + "---|" * len(by_obj)]
    idx = {(r["pass"], r["chain"], r["object"]): r for r in rows}
    seen = []
    for r in rows:
        k = (r["pass"], r["chain"])
        if k in seen:
            continue
        seen.append(k)
        cells = []
        for n in sorted(by_obj):
            x = idx.get((*k, n))
            if x is None:
                cells.append("–")
            elif not x["segmented"]:
                cells.append("not segmented")
            else:
                a, b = x["recon_fmin_mu0.5"], x["truth_fmin_mu0.5"]
                cells.append(("**fail**" if a is None else f"{a:g}") + f" ({fnum(b, '{:g}')})")
        L.append(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
    fails = [r for r in rows if not r["transfer_success_nominal"] or r["recon_fmin_mu0.5"] is None]
    L += ["", f"## Grasps that fail on the true object ({len(fails)})", ""]
    if fails:
        L += ["| pass | chain | object | fails at | width error mm | centre along / across mm | top error mm | "
              "closing yaw vs control ° | succeeds on its own reconstruction |", "|---|---|---|---|---|---|---|---|---|"]
        for r in fails:
            where = "nominal" if not r["transfer_success_nominal"] else "μ×0.5 at 10 N"
            L.append(f"| {r['pass']} | {r['chain']} | {r['object']} | {where} | {fnum(r['width_error_mm'], '{:+.1f}')} | "
                     f"{fnum(r['centre_along_closing_mm'], '{:+.1f}')} / {fnum(r['centre_across_closing_mm'], '{:+.1f}')} | "
                     f"{fnum(r['top_error_mm'], '{:+.1f}')} | {fnum(r['closing_yaw_vs_truth_plan_deg'], '{:+.0f}')} | "
                     f"{r['recon_self_success']} |")
    else:
        L.append("None: every grasp planned on a reconstruction lifted its true object, at both friction levels.")
    prefix.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
