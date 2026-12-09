"""Cut a metric tabletop mesh into one simulation-ready asset per object.

Input: a reconstructed mesh (OpenMVS or 3DGS-TSDF) in the metric COLMAP frame, the pass's scale.json and
metric sparse model. Output folder:
  objects.json                  per object: footprint, height, volume, grasp-relevant widths, layout match
  <name>/visual.obj             the reconstructed surface of the object (open at the bottom, not watertight)
  <name>/solid.obj              watertight solid: the surface seen from above, filled down to the table
  <name>/parts/part_XX.obj      convex pieces of the solid (CoACD), used as MuJoCo collision geoms
  segmentation.png              top view of the clusters

Frame: the scorer's board frame (pilot/score_objects.py layout_frame), shifted so the reconstructed board surface
is z = 0: x = +u (marker 0 -> 2), y = +v, z = up, metres. Segmentation does not use the layout; the layout only
names the clusters (nearest expected position within match_radius_mm), so unknown scenes still work.

Known limitation of the solid: it is a height field (top surface extruded to the table), so overhangs are filled.
The tennis ball becomes a dome on a cylinder; the lighter's missing specular side stays missing.
"""
import argparse
import json
import sys
from pathlib import Path

import coacd
import matplotlib
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage import measure, morphology, segmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
from score_objects import fit_board_surface, layout_frame, to_board  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1e-3


def grid_index(uv, lo, cell, shape):
    ij = np.floor((uv - lo) / cell).astype(int)
    return np.clip(ij, 0, np.array(shape) - 1)


def heightfield_solid(pts_h, lo, cell, shape, dz):
    """Watertight solid from the top surface: per cell, the 98th-percentile height, median-filtered, holes in the
    footprint filled, extruded to z = 0. Returns trimesh (metres) and the per-cell top height (metres, 0 = empty)."""
    ij = grid_index(pts_h[:, :2], lo, cell, shape)
    lin = ij[:, 0] * shape[1] + ij[:, 1]
    order = np.lexsort((pts_h[:, 2], lin))
    lin_s, h_s = lin[order], pts_h[order, 2]
    starts = np.flatnonzero(np.r_[True, lin_s[1:] != lin_s[:-1]])
    ends = np.r_[starts[1:], len(lin_s)]
    top = np.zeros(shape[0] * shape[1])
    count = np.zeros(shape[0] * shape[1], int)
    for s, e in zip(starts, ends):
        top[lin_s[s]] = h_s[s + int(0.98 * (e - s - 1))]
        count[lin_s[s]] = e - s
    top = top.reshape(shape)
    occ = count.reshape(shape) >= 2
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=1)
    occ = ndimage.binary_fill_holes(occ)
    occ = ndimage.binary_opening(occ, structure=np.ones((3, 3)))
    filled = ndimage.grey_closing(np.where(occ, top, 0.0), size=(3, 3))  # fill cells with no top samples
    top = np.where(occ, ndimage.median_filter(filled, size=3), 0.0)
    nz = int(np.ceil(top.max() / dz)) + 1
    vol = np.zeros((shape[0] + 2, shape[1] + 2, nz + 2), np.float32)
    zc = (np.arange(nz) + 0.5) * dz
    vol[1:-1, 1:-1, 1:-1] = (zc[None, None, :] <= top[:, :, None]).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5, spacing=(cell, cell, dz))
    verts = verts - np.array([cell, cell, dz]) + np.array([lo[0] + cell / 2, lo[1] + cell / 2, 0.0])
    verts[:, 2] = np.clip(verts[:, 2] - dz / 2, 0.0, None)  # marching cubes puts the bottom half a voxel up
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh, top


def widths(pts, z, angles_deg, band=2 * MM):
    """Extent of the reconstructed surface in the slice |height - z| < band along each in-plane direction (0.5-99.5
    percentile, so a few stray samples do not widen it), and the slice centre along that direction."""
    xy = pts[np.abs(pts[:, 2] - z) < band, :2]
    if len(xy) < 50:
        return None
    out = []
    for a in np.radians(angles_deg):
        d = np.array([np.cos(a), np.sin(a)])
        nrm = np.array([-d[1], d[0]])
        lo, hi = np.percentile(xy @ d, [0.5, 99.5])
        out.append({"yaw_deg": float(np.degrees(a)), "width_m": float(hi - lo),
                    "centre_xy_m": ((lo + hi) / 2 * d + np.median(xy @ nrm) * nrm).tolist()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", type=Path)
    ap.add_argument("scale_json", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--layout", type=Path, help="optional: name clusters by the nearest layout uv_mm")
    ap.add_argument("--samples", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--contact-mm", type=float, default=3.0, help="surface below this height is board, not object")
    ap.add_argument("--cell-mm", type=float, default=2.0, help="clustering grid")
    ap.add_argument("--solid-cell-mm", type=float, default=1.0, help="height-field grid of the solid")
    ap.add_argument("--seed-height-mm", type=float, default=10.0,
                    help="clusters are seeded by surface above this height (lower objects are not graspable anyway)")
    ap.add_argument("--grow-mm", type=float, default=4.0, help="lower surface joins a seed within this distance")
    ap.add_argument("--split-mm", type=float, default=6.0,
                    help="split a footprint at a neck this much narrower (in half-width) than both sides")
    ap.add_argument("--min-area-mm2", type=float, default=150.0)
    ap.add_argument("--min-peak-mm", type=float, default=8.0)
    ap.add_argument("--region-margin-mm", type=float, default=30.0)
    ap.add_argument("--coacd-threshold", type=float, default=0.04)
    ap.add_argument("--max-parts", type=int, default=24)
    args = ap.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.out_dir}")

    frame = layout_frame(args.scale_json, args.model)
    raw = trimesh.load(args.mesh, force="mesh", process=False)
    mesh = trimesh.Trimesh(to_board(frame, raw.vertices), raw.faces, process=False)
    pts, fidx = trimesh.sample.sample_surface(mesh, args.samples, seed=args.seed)
    hull = ConvexHull(frame["corner_uv"])
    margin = args.region_margin_mm * MM
    region = np.max(pts[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1) <= margin
    plane, fit = fit_board_surface(pts, pts[:, 2], region, 20 * MM, args.seed)

    def above_plane(p):
        return p[:, 2] - (p[:, :2] @ plane[:2] + plane[2])

    hs = above_plane(pts)
    pts_t = np.column_stack([pts[:, :2], hs])  # table frame: board surface at z = 0
    above = region & (hs > args.contact_mm * MM) & (hs < 0.4)

    outline = frame["corner_uv"][hull.vertices]
    cell = args.cell_mm * MM
    lo = outline.min(axis=0) - margin
    shape = tuple(np.ceil((outline.max(axis=0) + margin - lo) / cell).astype(int) + 1)
    ij = grid_index(pts[:, :2], lo, cell, shape)
    lin = ij[:, 0] * shape[1] + ij[:, 1]
    counts = np.bincount(lin[above], minlength=shape[0] * shape[1]).reshape(shape)
    cell_peak = np.zeros(shape[0] * shape[1])
    np.maximum.at(cell_peak, lin[above], hs[above])
    cell_peak = cell_peak.reshape(shape)
    # Clustering in three steps.
    # 1. Seeds: cells whose surface rises above --seed-height-mm (lower objects are not graspable by this gripper).
    # 2. Neck split: a seed footprint made of two objects joined by a reconstructed membrane (seen in the dim pass:
    #    ball and can joined by a 25 mm-high, 30 mm-wide bridge) is cut at its neck by a watershed of the footprint's
    #    distance transform; markers are its maxima that stand at least --split-mm above the neck.
    # 3. Lower occupied cells (bases, low skirts between objects) join the nearest seed within --grow-mm.
    occupied = counts >= 3
    # objects whose top is missing (glossy lighter, poorly reconstructed box top) appear as rings of side wall: close
    # small gaps in the ring and fill it, so the distance transform sees a solid footprint, not thin walls
    tall = occupied & (cell_peak >= args.seed_height_mm * MM)
    tall = ndimage.binary_fill_holes(ndimage.binary_closing(tall, np.ones((3, 3)), iterations=2, border_value=0))
    edt = ndimage.distance_transform_edt(tall) * args.cell_mm
    # one marker per distance dome standing >= split_mm above its saddle: regional maxima of the reconstruction of
    # (edt - h) under edt (h_maxima alone marks scattered cells of a flat ridge, splitting elongated objects)
    domes = morphology.reconstruction(edt - args.split_mm, edt, method="dilation")
    markers, _ = ndimage.label(morphology.local_maxima(domes, connectivity=2) & tall, structure=np.ones((3, 3)))
    seed_lab = segmentation.watershed(-edt, markers, mask=tall)
    n_lab = int(seed_lab.max())
    gap, (ii, jj) = ndimage.distance_transform_edt(seed_lab == 0, return_indices=True)
    labels = np.where(occupied & (gap * args.cell_mm <= args.grow_mm), seed_lab[ii, jj], 0)

    layout = json.loads(args.layout.read_text()) if args.layout else None
    expected = {}
    if layout:
        for o in layout["objects"]:
            if "uv_mm" in o:
                expected[o["name"]] = np.array(o["uv_mm"]) * MM
        radius = layout.get("match_radius_mm", 25.0) * MM

    args.out_dir.mkdir(parents=True)
    vert_h = above_plane(mesh.vertices)
    vert_ij = grid_index(mesh.vertices[:, :2], lo, cell, shape)
    objects, fig_clusters = [], []
    for lab in range(1, n_lab + 1):
        mask = labels == lab
        area = mask.sum() * args.cell_mm ** 2
        pk = cell_peak[mask].max() / MM
        if area < args.min_area_mm2 or pk < args.min_peak_mm:
            continue
        cells = np.argwhere(mask)
        centre = lo + (cells.mean(axis=0) + 0.5) * cell
        name, dist = f"object_{len(objects)}", None
        for n, e in expected.items():
            d = float(np.linalg.norm(e - centre))
            if d <= radius and (dist is None or d < dist) and n not in [o["name"] for o in objects]:
                name, dist = n, d
        grown = ndimage.binary_dilation(mask, structure=np.ones((3, 3)))
        sel = above & grown.ravel()[lin]
        obj_dir = args.out_dir / name
        (obj_dir / "parts").mkdir(parents=True)

        # visual: faces whose three vertices lie in the cluster footprint above the contact height
        vin = grown[vert_ij[:, 0], vert_ij[:, 1]] & (vert_h > args.contact_mm * MM)
        fsel = vin[mesh.faces].all(axis=1)
        vis = trimesh.Trimesh(np.column_stack([mesh.vertices[:, :2], vert_h]), mesh.faces[fsel], process=False)
        vis.remove_unreferenced_vertices()
        comps = vis.split(only_watertight=False)
        if len(comps) > 1:  # drop small disconnected floaters
            big = max(len(c.faces) for c in comps)
            vis = trimesh.util.concatenate([c for c in comps if len(c.faces) >= 0.02 * big])
        vis.export(obj_dir / "visual.obj")

        scell = args.solid_cell_mm * MM
        slo = pts_t[sel, :2].min(axis=0) - 3 * scell
        sshape = tuple(np.ceil((pts_t[sel, :2].max(axis=0) + 3 * scell - slo) / scell).astype(int) + 1)
        solid, top = heightfield_solid(pts_t[sel], slo, scell, sshape, 1.0 * MM)
        solid.export(obj_dir / "solid.obj")

        cm = coacd.Mesh(solid.vertices, solid.faces)
        parts = coacd.run_coacd(cm, threshold=args.coacd_threshold, max_convex_hull=args.max_parts,
                                preprocess_mode="off", seed=args.seed)
        part_files, part_vol = [], 0.0
        for k, (v, f) in enumerate(parts):
            p = trimesh.Trimesh(v, f, process=True).convex_hull
            if p.volume < 1e-9:
                continue
            fn = f"parts/part_{k:02d}.obj"
            p.export(obj_dir / fn)
            part_files.append(fn)
            part_vol += p.volume

        height = float(np.percentile(pts_t[sel, 2], 99.5))
        angles = np.arange(0, 180, 5)
        z_levels = {f"{int(f * 100)}pct": f * height for f in (0.25, 0.5, 0.75)}
        objects.append({
            "name": name, "layout_match_distance_mm": None if dist is None else dist / MM,
            "centroid_xy_m": centre.tolist(), "footprint_area_mm2": float((top > 0).sum() * args.solid_cell_mm ** 2),
            "height_m": height, "solid_volume_cm3": float(solid.volume * 1e6), "solid_watertight": bool(solid.is_watertight),
            "convex_parts": part_files, "convex_parts_volume_cm3": part_vol * 1e6,
            "visual_faces": int(len(vis.faces)),
            "aabb_m": [pts_t[sel].min(axis=0).tolist(), pts_t[sel].max(axis=0).tolist()],
            "cross_section_widths": {k: widths(pts_t[sel], z, angles) for k, z in z_levels.items()},
            "heightfield": {"origin_xy_m": slo.tolist(), "cell_m": scell, "file": "heightfield.npy"},
        })
        np.save(obj_dir / "heightfield.npy", top.astype(np.float32))
        fig_clusters.append((name, cells))
        print(f"{name:15s} area {area:7.0f} mm2  h {height / MM:5.1f} mm  solid {solid.volume * 1e6:6.1f} cm3  "
              f"parts {len(part_files):2d}  visual faces {len(vis.faces)}")

    report = {"mesh": str(args.mesh), "scale_json": str(args.scale_json), "model": str(args.model),
              "frame": "board frame (score_objects.layout_frame), board surface at z = 0; x = +u, y = +v, z = up; metres",
              "board_frame": {"origin_world_m": frame["origin"].tolist(), "R_rows_u_v_n": frame["R"].tolist()},
              "board_plane_fit": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in fit.items()},
              "plane_h_eq_a_u_b_v_c": plane.tolist(), "params": {k: str(v) for k, v in vars(args).items()},
              "objects": objects}
    (args.out_dir / "objects.json").write_text(json.dumps(report, indent=1))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.log1p(counts.T), origin="lower", cmap="Greys",
              extent=[lo[0] / MM, (lo[0] + shape[0] * cell) / MM, lo[1] / MM, (lo[1] + shape[1] * cell) / MM])
    for name, cells in fig_clusters:
        xy = (lo + (cells + 0.5) * cell) / MM
        ax.scatter(xy[:, 0], xy[:, 1], s=1, alpha=0.4)
        ax.text(*xy.mean(axis=0), name, fontsize=8, ha="center")
    ax.set_xlabel("u (mm)"), ax.set_ylabel("v (mm)"), ax.set_title(Path(args.mesh).name)
    fig.savefig(args.out_dir / "segmentation.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
