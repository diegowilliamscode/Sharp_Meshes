"""BAD-Gaussians (original frames) vs. the stock gsplat baseline, object by object, both scenes.

Fetches bad_20261205/<group>/<pass>/score_{tsdf,tsdf_opaque}/score_objects.json (+ fusion.json, timing) from the
PVC into this folder, writes summary_bad.csv in the same columns as group*/summary.csv (chain "original",
backend "bad_tsdf" / "bad_tsdf_opaque"), and report_bad.md comparing, per pass and object, Chamfer and F@2mm of:
  stock gsplat on the original frames, stock gsplat on the best restoration chain, and BAD-Gaussians.
Run from the repo root: .venv/bin/python pilot/results/score_objects_tests/bad_20261205/compare_bad.py
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parent
sys.path.insert(0, str(T / "group1"))
NS, POD = "ucsdarclab", "sharp-meshes-sync4"
BASE = "/data/sharp_meshes/heldout_20261202/bad_20261205"
PASSES = {"group1": {"T02": "T02", "T04": "T04", "8ms_run2": "T08", "T16": "T16", "T30": "T30", "dim_8ms_1600": "dim"},
          "group2": {"T02": "T02", "T04": "T04", "T08": "T08", "T16": "T16", "T30": "T30", "dim_8ms_1600": "dim"}}
KINDS = {"tsdf": "bad_tsdf", "tsdf_opaque": "bad_tsdf_opaque"}


def kcat(remote):
    r = subprocess.run(["kubectl", "--context", "nautilus", "-n", NS, "exec", POD, "--", "cat", remote],
                       capture_output=True, timeout=300)
    return r.stdout if r.returncode == 0 else None


def rows_from(d, role, chain, backend):
    rows = []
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
    return rows


def fnum(x):
    return float(x) if x not in (None, "") else None


def cell(r):
    if r is None:
        return "–"
    if r["status"] != "detected" or fnum(r["chamfer_mm"]) is None:
        return r["status"]
    return f"{fnum(r['chamfer_mm']):.2f} / {fnum(r['f2']):.2f}"


def main():
    out_rows, meta = [], {}
    for g, passes in PASSES.items():
        for p, role in passes.items():
            local = HERE / g / p
            for f in ["timing.json", "mesh/fusion.json", "metric/to_metric.json"] + \
                     [f"score_{k}/score_objects.json" for k in KINDS]:
                dst = local / f
                if not dst.exists():
                    data = kcat(f"{BASE}/{g}/{p}/{f}")
                    if data:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(data)
            meta[(g, role)] = {f: json.loads((local / f).read_text()) for f in
                               ["timing.json", "mesh/fusion.json", "metric/to_metric.json"] if (local / f).exists()}
            for k, backend in KINDS.items():
                j = local / f"score_{k}" / "score_objects.json"
                if j.exists():
                    rows = rows_from(json.loads(j.read_text()), role, "original", backend)
                    out_rows.extend(dict(r, scene=g) for r in rows)
    if not out_rows:
        sys.exit("no BAD-Gaussians scores yet")
    with open(HERE / "summary_bad.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    lines = ["# BAD-Gaussians vs. stock gsplat (TSDF meshes, original frames)", "",
             "Cells are Chamfer mm / F-score at 2 mm (lower / higher is better). `best chain` is the restoration chain "
             "with the lowest stock-gsplat Chamfer for that object. Same TSDF settings (2 mm voxel, 1 cm truncation, "
             "1 m depth, train views), same scorer and layout.", ""]
    for g in PASSES:
        base = list(csv.DictReader(open(T / g / "summary.csv")))
        bad = [r for r in out_rows if r["scene"] == g]
        lines += [f"## {g}", ""]
        for mesh, bk in [("all Gaussians", "tsdf"), ("opacity > 0.5", "tsdf_opaque")]:
            stock = "gs3d_tsdf" if bk == "tsdf" else "gs3d_tsdf_opaque"
            lines += [f"### Mesh from {mesh}", "",
                      "| pass | object | stock gsplat, original | stock gsplat, best chain | BAD-Gaussians, original |",
                      "|---|---|---|---|---|"]
            for role in PASSES[g].values():
                objs = [r["object"] for r in base if r["pass"] == role and r["chain"] == "original" and r["backend"] == stock]
                for o in objs:
                    orig = next((r for r in base if r["pass"] == role and r["chain"] == "original"
                                 and r["backend"] == stock and r["object"] == o), None)
                    cands = [r for r in base if r["pass"] == role and r["backend"] == stock and r["object"] == o
                             and r["chain"] != "original" and fnum(r["chamfer_mm"]) is not None]
                    best = min(cands, key=lambda r: fnum(r["chamfer_mm"]), default=None)
                    b = next((r for r in bad if r["pass"] == role and r["backend"] == KINDS[bk] and r["object"] == o), None)
                    lines.append(f"| {role} | {o} | {cell(orig)} | {cell(best)}" + (f" ({best['chain']})" if best else "")
                                 + f" | {cell(b)} |")
            lines.append("")
        lines += ["### Runs", "", "| pass | GPU | train min | Gaussians | transform check median mm | ns→metric fit max mm / deg |",
                  "|---|---|---|---|---|---|"]
        for role in PASSES[g].values():
            m = meta.get((g, role), {})
            t, fu, tm = m.get("timing.json", {}), m.get("mesh/fusion.json", {}), m.get("metric/to_metric.json", {})
            lines.append(f"| {role} | {t.get('gpu', '–').split(' (UUID')[0].replace('GPU 0: ', '')} | "
                         f"{t['train_seconds'] / 60:.0f} | " if t else f"| {role} | – | – | ")
            lines[-1] += (f"{fu.get('num_gaussians', '–')} | {fu.get('transform_check', {}).get('median_mm', float('nan')):.2f} | "
                          if fu else "– | – | ")
            lines[-1] += (f"{tm['centre_residual_mm']['max']:.2f} / {tm['rotation_residual_deg']['max']:.3f} |" if tm else "– |")
        lines.append("")
    (HERE / "report_bad.md").write_text("\n".join(lines) + "\n")
    print((HERE / "report_bad.md").read_text())


if __name__ == "__main__":
    main()
