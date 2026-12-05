"""Score a metric mesh of several known objects standing on the printed ArUco scale board.

Pipeline (all lengths in metres internally, reported in mm):

1. Board frame. Plane and centre from the 16 triangulated marker corners in scale.json, normal toward
   the cameras (board_frame() from object_on_board.py). The in-plane axes are re-anchored to the
   markers so the frame is right-handed and the same on every reconstruction of the same printed board:
   origin = mean of the 16 corners, +u = from marker 0's centre toward marker 2's centre (projected into
   the plane), +v = normal x u, +h = toward the cameras. (board_frame()'s own SVD axes can come out
   mirrored, which would mirror chiral CAD references.) Layout positions are given in this frame.
2. Segmentation. The mesh is sampled (seeded, area-weighted, default 2,000,000 samples like
   object_on_board.py). A robust plane is fitted to the reconstructed board (TSDF meshes can sit a few mm
   off the marker plane); segmentation heights are measured from it. Samples higher than
   max(--min-height-mm, --noise-k x the board's RMS roughness) and lower than --max-height-mm above it, belonging to 3D voxel components that reach within
   --ground-mm of the board (drops floaters), inside the marker hull grown by --region-margin-mm, are binned on a --cell-mm grid in the board
   plane; occupied cells (>= --min-cell-samples) form 8-connected clusters; clusters smaller than
   --min-area-mm2 or lower than max(--min-peak-mm, threshold + 2 mm) are dropped (board noise).
3. Labelling. A layout object with an expected board-plane position (uv_mm, uv_m or near_marker) takes
   the cluster with the nearest occupied cell, if within match_radius_mm; when several objects claim one
   cluster, its cells are split by nearest expected position. An object with no position is matched to
   the remaining clusters by size and fit: size cost = |log(peak / reference height)| + 0.5 |log(footprint
   area / reference top-down area)| (must be <= auto_max_cost, default 0.4); for size-plausible pairs a
   quick yaw-search fit gives the truncated mean distance (must be <= geom_max_mm, default 4 mm); Hungarian
   assignment on size cost + fit / geom_scale_mm (5 mm), with an "unmatched" option per object.
4. Alignment with scale fixed. The reference rests on the plane at the cluster's footprint centroid;
   a yaw search (--yaw-step-deg, over the reference's symmetry period) with translation-only ICP picks
   the start, then trimmed point-to-plane ICP over yaw + in-plane translation ("align": "yaw", default)
   or, additionally, full rigid motion ("align": "rigid", for lying objects). Never scale.
5. Visible reference surface. Reference samples within --contact-mm of the board are dropped (the same
   height cut is applied to the reconstruction), and, unless --no-visibility, so are samples not seen by
   any registered camera of the COLMAP model (camera-facing and passing a z-buffer test against the
   reference itself and the reconstructed geometry of the other objects).
6. Metrics per object: symmetric unsquared Chamfer (mean of the two directed mean point-to-surface
   distances, equal-size area-weighted sample sets, exact point-to-triangle distances), precision /
   recall / F-score at 2 and 5 mm, normal consistency, floating surface fraction in the object's
   neighbourhood, and dimension errors (sphere: least-squares sphere fit; box: face positions;
   cylinder: wall circle fit + top height, same rules as object_on_board.py).

Reference specs (in layout.json):
  {"type": "sphere", "diameter_mm": d}
  {"type": "box", "dims_mm": [a, b, c]}          c is the vertical extent as the object stands
  {"type": "cylinder", "diameter_mm": d, "height_mm": h, "lying": false}
  {"type": "mesh", "path": "x.ply", "units": "mm"|"m", "up_axis": "+z", "rest_rotation_deg": [rx, ry, rz],
   "yaw_symmetry_deg": 360}                        path relative to layout.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pycolmap
import trimesh
from matplotlib.path import Path as Polygon
from scipy import ndimage, sparse
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_on_board import board_frame, fit_circle  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1e-3
SCORER_VERSION = "2026-12-03 sphere-shell"


# ----------------------------------------------------------------------------------------------- frame
def layout_frame(scale_path, model_path):
    centroid, u_axis, v_axis, normal, _ = board_frame(scale_path, model_path)
    report = json.loads(Path(scale_path).read_text())
    corners = {int(k): np.asarray(v, float) for k, v in report["marker_corners_m"].items()}
    synthesized = []
    if sorted(corners) != [0, 1, 2, 3] and len(set(corners) & {0, 1, 2, 3}) == 3:
        # One marker hidden (e.g. group2 marker 0). Markers sit on a square: 0 (-u,-v), 1 (-u,+v), 2 (+u,-v),
        # 3 (+u,+v), so the missing one is the parallelogram completion of the other three (corner order is the
        # same for every marker; about 2 mm per corner on group2 T30/T16). Its corners only stand in for the board
        # centre, the u axis and the board region; the plane normal still comes from the observed corners.
        # With all four markers present nothing below changes.
        k = ({0, 1, 2, 3} - set(corners)).pop()
        a, b = [j for j in corners if j != 3 - k]
        corners[k] = corners[a] + corners[b] - corners[3 - k]
        synthesized = [k]
        centroid = np.concatenate([corners[j] for j in range(4)]).mean(axis=0)
        centroid = centroid - normal * ((centroid - np.concatenate([corners[j] for j in (a, b, 3 - k)]).mean(0)) @ normal)
    centres = {k: c.mean(axis=0) for k, c in corners.items()}
    if 0 in centres and 2 in centres and 0 not in synthesized and 2 not in synthesized:
        u = centres[2] - centres[0]
        anchor = "marker 0 -> marker 2"
    elif 1 in centres and 3 in centres and synthesized:
        u = centres[3] - centres[1]
        anchor = f"marker 1 -> marker 3 (marker {synthesized[0]} not observed)"
    else:
        u = u_axis
        anchor = "SVD axis (markers 0 and 2 not both present)"
    u = u - normal * (u @ normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    R = np.stack([u, v, normal])  # rows = board axes in world coordinates
    allc = np.concatenate([corners[k] for k in sorted(corners)])
    corner_uv = (allc - centroid) @ R[:2].T
    return {"origin": centroid, "R": R, "corner_uv": corner_uv,
            "marker_uv": {k: (c - centroid) @ R[:2].T for k, c in centres.items()},
            "u_anchor": anchor, "synthesized_markers": synthesized,
            "board_frame_svd_det": float(np.linalg.det(np.stack([u_axis, v_axis, normal])))}


def to_board(frame, pts):
    return (pts - frame["origin"]) @ frame["R"].T


def to_world(frame, pts):
    return frame["origin"] + pts @ frame["R"]


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def inv(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rot_z(deg):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    return T


def trans(t):
    T = np.eye(4)
    T[:3, 3] = t
    return T


# -------------------------------------------------------------------------------------------- geometry
def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (N, 3). Ericson, Real-Time Collision Detection 5.1.5."""
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    def div(n, d):
        return np.divide(n, d, out=np.zeros_like(n), where=d != 0)

    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    v, w = div(vb, denom), div(vc, denom)
    res = a + ab * v[:, None] + ac * w[:, None]  # interior
    done = np.zeros(len(p), bool)
    cases = [
        ((d1 <= 0) & (d2 <= 0), a),
        ((d3 >= 0) & (d4 <= d3), b),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + div(d1, d1 - d3)[:, None] * ab),
        ((d6 >= 0) & (d5 <= d6), c),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + div(d2, d2 - d6)[:, None] * ac),
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
         b + div(d4 - d3, (d4 - d3) + (d5 - d6))[:, None] * (c - b)),
    ]
    for mask, value in cases:
        m = mask & ~done
        res[m] = value[m]
        done |= m
    return res


def edge_neighbours(faces, face_adjacency):
    """(F, 3) array of edge-adjacent faces, -1 where missing."""
    nb = np.full((len(faces), 3), -1)
    if len(face_adjacency):
        pairs = np.vstack([face_adjacency, face_adjacency[:, ::-1]])
        pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
        starts = np.concatenate([[0], np.cumsum(np.bincount(pairs[:, 0], minlength=len(faces)))[:-1]])
        rank = np.arange(len(pairs)) - starts[pairs[:, 0]]
        keep = rank < 3
        nb[pairs[keep, 0], rank[keep]] = pairs[keep, 1]
    return nb


class Surface:
    """Point-to-surface queries on a triangle mesh: candidate faces from the k nearest surface samples and
    face centroids, exact point-triangle distances, then a local descent over edge-adjacent faces."""

    def __init__(self, mesh, points, face_index):
        triangles, face_normals = mesh.triangles, mesh.face_normals
        self.neighbours = edge_neighbours(mesh.faces, mesh.face_adjacency)
        self.triangles, self.normals = triangles, face_normals
        self.points = points  # surface samples (also used for z-buffer splats)
        # face centroids join the candidate set so every face, however small, can be found
        cand = np.concatenate([points, triangles.mean(axis=1)])
        self.face_index = np.concatenate([face_index, np.arange(len(triangles))])
        self.tree = cKDTree(cand)

    def closest(self, q, k=12, chunk=100_000):
        dist = np.empty(len(q))
        cp = np.empty_like(q)
        face = np.empty(len(q), int)
        k = min(k, len(self.face_index))
        for s in range(0, len(q), chunk):
            qq = q[s:s + chunk]
            _, idx = self.tree.query(qq, k=k, workers=-1)
            idx = idx.reshape(len(qq), k)
            faces = self.face_index[idx]  # (n, k)
            tri = self.triangles[faces.ravel()]
            rep = np.repeat(qq, k, axis=0)
            c = closest_on_triangles(rep, tri[:, 0], tri[:, 1], tri[:, 2])
            d = np.linalg.norm(rep - c, axis=1).reshape(len(qq), k)
            best = np.argmin(d, axis=1)
            rows = np.arange(len(qq))
            bd, bc, bf = d[rows, best], c.reshape(len(qq), k, 3)[rows, best], faces[rows, best]
            for _ in range(4):  # descend to edge-adjacent faces while that gets closer
                nb = self.neighbours[bf]
                nb = np.where(nb >= 0, nb, bf[:, None])
                tri = self.triangles[nb.ravel()]
                rep3 = np.repeat(qq, 3, axis=0)
                c3 = closest_on_triangles(rep3, tri[:, 0], tri[:, 1], tri[:, 2])
                d3 = np.linalg.norm(rep3 - c3, axis=1).reshape(len(qq), 3)
                j = np.argmin(d3, axis=1)
                better = d3[rows, j] < bd - 1e-12
                if not better.any():
                    break
                bd[better] = d3[rows, j][better]
                bc[better] = c3.reshape(len(qq), 3, 3)[rows, j][better]
                bf[better] = nb[rows, j][better]
            dist[s:s + chunk], cp[s:s + chunk], face[s:s + chunk] = bd, bc, bf
        return dist, cp, face


# ------------------------------------------------------------------------------------------ references
AXES = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}


def build_reference(spec, layout_dir):
    """Returns dict with model-frame mesh (resting on z=0, footprint centred at the origin),
    T_rest (canonical -> model), yaw period (None = rotationally symmetric about the vertical)."""
    kind = spec["type"]
    T_rest = np.eye(4)
    if kind == "sphere":
        r = spec["diameter_mm"] / 2 * MM
        canon = trimesh.creation.icosphere(subdivisions=6, radius=r)
        canon.apply_translation([0, 0, r])
        period = None
    elif kind == "box":
        a, b, c = (x * MM for x in spec["dims_mm"])
        canon = trimesh.creation.box(extents=[a, b, c])
        canon.apply_translation([0, 0, c / 2])
        period = 90.0 if abs(a - b) < 0.5 * MM else 180.0
    elif kind == "cylinder":
        r, h = spec["diameter_mm"] / 2 * MM, spec["height_mm"] * MM
        canon = trimesh.creation.cylinder(radius=r, height=h, sections=512)
        canon.apply_translation([0, 0, h / 2])
        if spec.get("lying", False):
            T_rest = trans([0, 0, r]) @ np.vstack([np.column_stack([
                Rotation.from_euler("x", 90, degrees=True).as_matrix(), [0, 0, 0]]), [0, 0, 0, 1]]) @ trans([0, 0, -h / 2])
            period = 180.0
        else:
            period = None
    elif kind == "mesh":
        path = Path(spec["path"])
        if not path.is_absolute():
            path = Path(layout_dir) / path
        canon = trimesh.load(path, force="mesh", process=True)
        canon.apply_scale({"mm": MM, "m": 1.0, "cm": 10 * MM}[spec.get("units", "mm")])
        up = np.array(AXES[spec.get("up_axis", "+z")], float)
        R_up = trimesh.geometry.align_vectors(up, [0, 0, 1])
        canon.apply_transform(R_up)
        if "rest_rotation_deg" in spec:
            R = np.eye(4)
            R[:3, :3] = Rotation.from_euler("xyz", spec["rest_rotation_deg"], degrees=True).as_matrix()
            canon.apply_transform(R)
        lo, hi = canon.bounds
        canon.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
        if canon.is_watertight:
            canon.fix_normals()
        period = spec.get("yaw_symmetry_deg", 360.0)
        period = None if period in (0, None) else float(period)
    else:
        raise ValueError(f"unknown reference type {kind!r}")
    model = canon.copy()
    model.apply_transform(T_rest)
    return {"spec": spec, "kind": kind, "canon": canon, "model": model, "T_rest": T_rest, "period": period,
            "lying": bool(spec.get("lying", False))}


# ----------------------------------------------------------------------------------------------- ICP
def icp(P, ref_tree, ref_pts, ref_nrm, T, dofs, iters, thr0, thr_floor, tol=1e-7):
    """Trimmed point-to-plane ICP moving the reference (model frame -> board frame transform T) onto
    reconstruction points P (board frame). dofs: subset of 'rx','ry','rz','tu','tv','th'."""
    cols = [["rx", "ry", "rz", "tu", "tv", "th"].index(d) for d in dofs]
    thr = thr0
    info = {"iterations": 0}
    for it in range(iters):
        Pm = apply(inv(T), P)
        d, idx = ref_tree.query(Pm, distance_upper_bound=thr, workers=-1)
        ok = np.isfinite(d)
        if ok.sum() < 20:
            break
        q = apply(T, ref_pts[idx[ok]])
        n = ref_nrm[idx[ok]] @ T[:3, :3].T
        p = P[ok]
        o = q.mean(axis=0)
        r = np.einsum("ij,ij->i", p - q, n)
        J = np.column_stack([np.cross(q - o, n), n])[:, cols]
        x = np.linalg.lstsq(J, r, rcond=None)[0]
        full = np.zeros(6)
        full[cols] = x
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(full[:3]).as_matrix()
        D[:3, 3] = o - D[:3, :3] @ o + full[3:]
        T = D @ T
        thr = max(thr_floor, min(thr, 3 * np.median(d[ok])))
        info = {"iterations": it + 1, "inliers": int(ok.sum()), "trim_threshold_mm": thr / MM,
                "median_pair_distance_mm": float(np.median(d[ok]) / MM)}
        if np.linalg.norm(full[:3]) < tol and np.linalg.norm(full[3:]) < tol:
            break
    return T, info


def yaw_search(ref, P, centre_uv, args, rng, rp=None, rn=None):
    """Coarse placement: reference resting at centre_uv, translation-only ICP at each yaw step.
    Returns (cost_mm, T, yaw, search) with cost = mean min(d, 5 mm) from reconstruction to reference."""
    if rp is None:
        rp, rf = trimesh.sample.sample_surface(ref["model"], 20_000, seed=args.seed)
        rn = ref["model"].face_normals[rf]
    coarse = rng.choice(len(rp), min(len(rp), 20_000), replace=False)
    ctree, cp_, cn_ = cKDTree(rp[coarse]), rp[coarse], rn[coarse]
    sub = P[rng.choice(len(P), min(len(P), 5_000), replace=False)]
    base = trans([centre_uv[0], centre_uv[1], 0.0])
    yaws = [0.0] if ref["period"] is None else list(np.arange(0.0, ref["period"], args.yaw_step_deg))
    search = []
    best = None
    for yaw in yaws:
        T, _ = icp(sub, ctree, cp_, cn_, base @ rot_z(yaw), ["tu", "tv"], 6, 15 * MM, 2 * MM)
        d, _ = ctree.query(apply(inv(T), sub), workers=-1)
        cost = float(np.mean(np.minimum(d, 5 * MM)) / MM)
        search.append([float(yaw), cost])
        if best is None or cost < best[0]:
            best = (cost, T, yaw)
    return best[0], best[1], best[2], search


def align(ref, P, centre_uv, args, rng):
    model = ref["model"]
    n_dense = int(np.clip(model.area / MM ** 2 * args.ref_density, 50_000, 600_000))
    rp, rf = trimesh.sample.sample_surface(model, n_dense, seed=args.seed)
    rn = model.face_normals[rf]
    tree = cKDTree(rp)
    Pi = P[rng.choice(len(P), min(len(P), args.icp_points), replace=False)]
    cost0, T0, yaw0, search = yaw_search(ref, P, centre_uv, args, rng, rp, rn)
    best = (cost0, T0, yaw0)
    dofs = ["tu", "tv"] if ref["period"] is None else ["rz", "tu", "tv"]
    T, info = icp(Pi, tree, rp, rn, best[1], dofs, args.icp_iters, 10 * MM, args.trim_floor_mm * MM)
    stages = {"yaw_plane": info}
    if ref["spec"].get("align", ref.get("align", "yaw")) == "rigid":
        T, info = icp(Pi, tree, rp, rn, T, ["rx", "ry", "rz", "tu", "tv", "th"], args.icp_iters, 5 * MM,
                      args.trim_floor_mm * MM)
        stages["rigid"] = info
    yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    return T, {"yaw_search_best_deg": best[2], "yaw_search_cost_mm": best[0], "yaw_search": search,
               "dofs": dofs, "stages": stages, "final_yaw_deg": yaw, "translation_mm": (T[:3, 3] / MM).tolist(),
               "T_board_from_model": T.tolist(), "dense_reference_samples": n_dense, "icp_points": len(Pi)}, (rp, rf, tree)


# ----------------------------------------------------------------------------------------- visibility
def load_cameras(model_path):
    rec = pycolmap.Reconstruction(str(model_path))
    cams = []
    for image in rec.images.values():
        cfw = image.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        cams.append((np.asarray(cfw.matrix()), rec.cameras[image.camera_id], np.asarray(image.projection_center())))
    return cams


def visibility(points_w, normals_w, self_w, occluders_w, cams, scale, tol, min_views):
    views = np.zeros(len(points_w), int)
    for M, cam, centre in cams:
        W, H = int(np.ceil(cam.width * scale)), int(np.ceil(cam.height * scale))
        zbuf = np.full(W * H, np.inf)

        def project(X):
            pc = X @ M[:, :3].T + M[:, 3]
            front = pc[:, 2] > 1e-3
            pix = np.full(len(X), -1)
            z = pc[:, 2]
            if front.any():
                uv = np.asarray(cam.img_from_cam(pc[front])) * scale
                iu, iv = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
                inside = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
                fi = np.flatnonzero(front)
                pix[fi[inside]] = iv[inside] * W + iu[inside]
            return pix, z

        for X in (self_w, occluders_w):
            if len(X):
                pix, z = project(X)
                ok = pix >= 0
                np.minimum.at(zbuf, pix[ok], z[ok])
        pix, z = project(points_w)
        facing = np.einsum("ij,ij->i", normals_w, centre - points_w) > 0
        ok = (pix >= 0) & facing
        seen = np.zeros(len(points_w), bool)
        seen[ok] = z[ok] <= zbuf[pix[ok]] + tol
        views += seen
    return views >= min_views, views


# --------------------------------------------------------------------------------------- dimensions
def fit_sphere(X, iterations=5, keep_sigma=2.5):
    mask = np.ones(len(X), bool)
    for _ in range(iterations):
        A = np.column_stack([2 * X[mask], np.ones(mask.sum())])
        b = (X[mask] ** 2).sum(axis=1)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        c, r = sol[:3], np.sqrt(sol[3] + sol[:3] @ sol[:3])
        resid = np.linalg.norm(X - c, axis=1) - r
        sigma = 1.4826 * np.median(np.abs(resid[mask]))
        mask = np.abs(resid) <= keep_sigma * max(sigma, 1e-4)
    fit = least_squares(lambda s: np.linalg.norm(X[mask] - s[:3], axis=1) - s[3], np.r_[c, r], method="lm")
    c, r = fit.x[:3], abs(fit.x[3])
    resid = np.linalg.norm(X[mask] - c, axis=1) - r
    return c, r, mask, resid


def dimensions(ref, Xc):
    """Xc = reconstruction object samples in the reference's canonical frame (metres)."""
    spec, kind = ref["spec"], ref["kind"]
    if len(Xc) < 100:
        return None
    if kind == "sphere":
        nom = spec["diameter_mm"]
        r_nom = nom / 2 * MM
        rr = np.linalg.norm(Xc - [0, 0, r_nom], axis=1)
        shell = np.abs(rr - r_nom) < min(10 * MM, 0.3 * r_nom)  # outer shell only (TSDF meshes can have inner surfaces)
        if shell.sum() < 100:
            return None
        c, r, mask, resid = fit_sphere(Xc[shell])
        return {"diameter_mm": 2 * r / MM, "nominal_diameter_mm": nom, "diameter_error_mm": 2 * r / MM - nom,
                "centre_height_mm": c[2] / MM, "inlier_fraction": float(mask.mean()),
                "radial_rms_mm": float(np.sqrt(np.mean(resid ** 2)) / MM),
                "shell_fraction": float(shell.mean()),
                "rule": "least-squares sphere (algebraic init, 2.5-sigma MAD trimming, geometric refinement) to "
                        "reconstruction samples above the contact band within min(10 mm, 0.3 r) of the aligned "
                        "nominal sphere (drops inner surfaces)"}
    if kind == "box":
        nom = np.array(spec["dims_mm"], float) * MM
        half = nom / 2
        centre = np.array([0, 0, half[2]])
        pos, counts = {}, {}
        for k in range(3):
            others = [j for j in range(3) if j != k]
            central = np.all(np.abs(Xc[:, others] - centre[others]) < 0.7 * half[others], axis=1)
            win = min(10 * MM, 0.4 * nom[k])
            for sgn in (-1, 1):
                face = centre[k] + sgn * half[k]
                sel = central & (np.abs(Xc[:, k] - face) < win)
                counts[(k, sgn)] = int(sel.sum())
                pos[(k, sgn)] = float(np.median(Xc[sel, k])) if sel.sum() >= 20 else None
        if not ref["lying"] and ref["spec"].get("align", "yaw") != "rigid":
            pos[(2, -1)] = 0.0  # resting face = board plane by construction
        ext = [(pos[(k, 1)] - pos[(k, -1)]) / MM if pos[(k, 1)] is not None and pos[(k, -1)] is not None else None
               for k in range(3)]
        return {"extents_mm": ext, "nominal_mm": (nom / MM).tolist(),
                "errors_mm": [e - n if e is not None else None for e, n in zip(ext, nom / MM)],
                "sorted_extents_mm": sorted(e for e in ext if e is not None),
                "face_samples": {f"{'xyz'[k]}{'+' if s > 0 else '-'}": v for (k, s), v in counts.items()},
                "rule": "each face = median coordinate of samples within min(10 mm, 0.4 x dim) of the fitted face "
                        "and inside the central 70% of the other two dimensions; resting face = board plane; "
                        "extents in the order of dims_mm (a, b, c = vertical)"}
    if kind == "cylinder":
        r_nom, h_nom = spec["diameter_mm"] / 2 * MM, spec["height_mm"] * MM
        wall = (Xc[:, 2] > 0.15 * h_nom) & (Xc[:, 2] < 0.85 * h_nom) & \
               (np.abs(np.linalg.norm(Xc[:, :2], axis=1) - r_nom) < min(10 * MM, 0.5 * r_nom))
        if wall.sum() < 50:
            return None
        centre, radius, inl = fit_circle(Xc[wall, :2])
        rr = np.linalg.norm(Xc[:, :2] - centre, axis=1)
        within = rr < 0.7 * radius
        if not ref["lying"]:
            top = np.percentile(Xc[within, 2], 95) if within.sum() > 100 else None
            height = top / MM if top is not None else None
            hrule = "95th percentile of samples within 0.7 radius of the axis (base = board plane)"
        else:
            hi = within & (Xc[:, 2] > h_nom / 2)
            lo = within & (Xc[:, 2] < h_nom / 2)
            height = (np.percentile(Xc[hi, 2], 95) - np.percentile(Xc[lo, 2], 5)) / MM \
                if hi.sum() > 100 and lo.sum() > 100 else None
            hrule = "95th minus 5th percentile along the axis of samples within 0.7 radius (both caps needed)"
        r_wall = np.linalg.norm(Xc[wall, :2] - centre, axis=1) - radius
        return {"diameter_mm": 2 * radius / MM, "nominal_diameter_mm": spec["diameter_mm"],
                "diameter_error_mm": 2 * radius / MM - spec["diameter_mm"],
                "height_mm": height, "nominal_height_mm": spec["height_mm"],
                "height_error_mm": height - spec["height_mm"] if height is not None else None,
                "wall_samples": int(wall.sum()), "wall_inlier_fraction": float(inl.mean()),
                "wall_radial_rms_mm": float(np.sqrt(np.mean(r_wall[inl] ** 2)) / MM),
                "rule": "circle (fit_circle) to wall samples between 15% and 85% of the nominal height, within "
                        "min(10 mm, r/2) of the fitted wall; height: " + hrule}
    return None


# ------------------------------------------------------------------------------------- segmentation
def fit_board_surface(pts, h, region, band, seed, iterations=8, keep_sigma=2.5):
    """Robust plane h = a u + b v + c through the reconstructed board (samples within +-band of the marker
    plane), so segmentation follows the reconstruction's own board even when it is offset or tilted."""
    idx = np.flatnonzero(region & (np.abs(h) < band))
    if len(idx) < 1000:
        return np.zeros(3), {"fitted": False, "samples": int(len(idx))}
    idx = np.random.default_rng(seed).choice(idx, min(len(idx), 300_000), replace=False)
    A = np.column_stack([pts[idx, :2], np.ones(len(idx))])
    y = h[idx]
    coef = np.array([0.0, 0.0, np.median(y)])
    mask = np.ones(len(idx), bool)
    for _ in range(iterations):
        res = y - A @ coef
        sigma = 1.4826 * np.median(np.abs(res[mask]))
        mask = np.abs(res) <= keep_sigma * max(sigma, 0.5 * MM)
        coef = np.linalg.lstsq(A[mask], y[mask], rcond=None)[0]
    res = y[mask] - A[mask] @ coef
    return coef, {"fitted": True, "offset_at_centre_mm": coef[2] / MM,
                  "tilt_deg": float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))),
                  "inlier_fraction": float(mask.mean()), "inlier_rms_mm": float(np.sqrt(np.mean(res ** 2)) / MM),
                  "samples": int(len(idx)),
                  "note": "robust plane through reconstructed samples within +-band of the marker plane; segmentation, the "
                          "reconstruction's contact cut and the floating rule use heights above this plane, references "
                          "rest on the marker plane"}


def grounded(pts, hs, above, lo_uv, voxel, ground):
    """Samples of 3D voxel components (26-connected) that come down to within `ground` of the board."""
    v = np.floor(np.column_stack([pts[above, :2] - lo_uv, hs[above, None]]) / voxel).astype(int)
    v -= v.min(axis=0)
    grid = np.zeros(v.max(axis=0) + 1, bool)
    grid[v[:, 0], v[:, 1], v[:, 2]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    sample_lab = lab[v[:, 0], v[:, 1], v[:, 2]]
    lowest = ndimage.minimum(np.broadcast_to(np.arange(grid.shape[2]), grid.shape), lab, np.arange(1, n + 1))
    hmin = hs[above].min()
    ok_lab = np.r_[False, hmin + (np.asarray(lowest) + 1) * voxel <= hmin + ground + voxel]
    out = np.zeros(len(pts), bool)
    out[np.flatnonzero(above)[ok_lab[sample_lab]]] = True
    return out


# -------------------------------------------------------------------------------------- floating area
def floating_fraction(mesh_b, centroids_b, cent_hs, T, lo, hi, neigh, contact, foreign):
    cm = apply(inv(T), centroids_b)
    above_world = cent_hs > contact
    sel = np.all((cm >= lo - neigh) & (cm <= hi + neigh), axis=1)
    sel &= (cm[:, 2] >= -neigh) & ~(foreign & above_world)
    faces = np.flatnonzero(sel)
    if not np.any(sel & above_world):
        return None
    F = mesh_b.faces[faces]
    used, inverse = np.unique(F.ravel(), return_inverse=True)
    # merge coincident vertices so components follow geometry, not vertex indexing
    _, key = np.unique(np.round(mesh_b.vertices[used] / 1e-7).astype(np.int64), axis=0, return_inverse=True)
    Fl = key.ravel()[inverse].reshape(F.shape)
    nv = Fl.max() + 1
    rows = np.concatenate([Fl[:, 0], Fl[:, 1]])
    cols = np.concatenate([Fl[:, 1], Fl[:, 2]])
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv))
    _, label = sparse.csgraph.connected_components(graph, directed=False)
    flab = label[Fl[:, 0]]
    area = mesh_b.area_faces[faces]
    up = above_world[faces]
    touches = np.zeros(flab.max() + 1, bool)
    touches[np.unique(flab[~up])] = True
    up_area = np.bincount(flab[up], weights=area[up], minlength=len(touches))
    supported = touches.copy()
    supported[np.argmax(up_area)] = True
    floating = up & ~supported[flab]
    return {"floating_area_fraction": float(area[floating].sum() / area[up].sum()),
            "floating_area_mm2": float(area[floating].sum() / MM ** 2), "area_above_contact_mm2": float(area[up].sum() / MM ** 2),
            "components": int(len(np.unique(flab))), "floating_components": int(len(np.unique(flab[floating]))),
            "rule": "faces with centroid in the reference bounding box grown by --neighbourhood-mm (down to -neighbourhood "
                    "below the board), minus faces above the contact height in cells of other labelled objects; vertex-connected components; a component is supported if it has a face at or "
                    "below the contact height or is the largest component above it; fraction = unsupported area above "
                    "the contact height / all area above the contact height"}


# ----------------------------------------------------------------------------------------------- main
def expected_uv(obj, frame):
    if "uv_mm" in obj:
        return np.array(obj["uv_mm"], float) * MM
    if "uv_m" in obj:
        return np.array(obj["uv_m"], float)
    if "near_marker" in obj:
        return frame["marker_uv"][int(obj["near_marker"])]
    raise ValueError(f"object {obj.get('name')!r} needs uv_mm, uv_m or near_marker")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def score(args):
    t0 = time.time()
    if args.out_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output folder {args.out_dir}")
    layout = json.loads(args.layout.read_text())
    frame = layout_frame(args.scale_json, args.model)
    rng = np.random.default_rng(args.seed)

    mesh_w = trimesh.load(args.mesh, force="mesh", process=False)
    mesh = trimesh.Trimesh(vertices=to_board(frame, mesh_w.vertices), faces=mesh_w.faces, process=False)
    pts, fidx = trimesh.sample.sample_surface(mesh, args.samples, seed=args.seed)
    nrm = mesh.face_normals[fidx]
    h = pts[:, 2]
    timings = {"load_and_sample_s": time.time() - t0}

    # ---- segmentation
    hull = ConvexHull(frame["corner_uv"])
    outline = frame["corner_uv"][hull.vertices]
    margin = args.region_margin_mm * MM
    region = np.max(pts[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1) <= margin
    cell = args.cell_mm * MM
    lo_uv = outline.min(axis=0) - margin
    shape = np.ceil((outline.max(axis=0) + margin - lo_uv) / cell).astype(int) + 1
    ij = np.floor((pts[:, :2] - lo_uv) / cell).astype(int)
    ij = np.clip(ij, 0, shape - 1)
    lin = ij[:, 0] * shape[1] + ij[:, 1]
    plane, board_fit = fit_board_surface(pts, h, region, args.board_band_mm * MM, args.seed)
    hs = h - (pts[:, :2] @ plane[:2] + plane[2])  # height above the reconstructed board
    seg_h = max(args.min_height_mm, args.noise_k * board_fit.get("inlier_rms_mm", 0.0))
    min_peak = max(args.min_peak_mm, seg_h + 2.0)
    board_fit.update({"segmentation_height_mm": seg_h, "min_peak_mm": min_peak})
    above = region & (hs > seg_h * MM) & (hs < args.max_height_mm * MM)
    n_above = int(above.sum())
    if not args.no_floater_filter and above.any():
        above = grounded(pts, hs, above, lo_uv, cell, args.ground_mm * MM)
    board_fit["segmentation_samples_dropped_as_ungrounded"] = n_above - int(above.sum())
    counts = np.bincount(lin[above], minlength=shape[0] * shape[1]).reshape(shape)
    occupied = counts >= args.min_cell_samples
    labels, n_lab = ndimage.label(occupied, structure=np.ones((3, 3)))
    cell_peak = np.zeros(shape[0] * shape[1])
    np.maximum.at(cell_peak, lin[above], hs[above])
    cell_peak = cell_peak.reshape(shape)
    clusters = []
    keep_label = np.zeros(n_lab + 1, bool)
    for lab in range(1, n_lab + 1):
        cells = np.argwhere(labels == lab)
        area = len(cells) * (args.cell_mm ** 2)
        pk = float(cell_peak[labels == lab].max()) / MM
        ok = area >= args.min_area_mm2 and pk >= min_peak
        if ok:
            keep_label[lab] = True
            cuv = lo_uv + (cells + 0.5) * cell
            in_lab = above & (labels.ravel()[lin] == lab)
            clusters.append({"id": len(clusters), "label": lab, "centroid_uv_mm": (cuv.mean(axis=0) / MM).tolist(),
                             "area_mm2": area, "peak_height_mm": pk,
                             "peak_p995_mm": float(np.percentile(h[in_lab], 99.5) / MM),  # marker frame
                             "cells": cells, "assigned_to": []})
    timings["segmentation_s"] = time.time() - t0 - sum(timings.values())

    contact = args.contact_mm * MM

    def cells_selection(cells):
        mask = np.zeros(shape, bool)
        mask[cells[:, 0], cells[:, 1]] = True
        in_cells = ndimage.binary_dilation(mask, structure=np.ones((3, 3))).ravel()[lin]
        return region & in_cells & (hs > contact) & (hs < args.max_height_mm * MM), in_cells

    # ---- labelling
    layout_dir = args.layout.resolve().parent
    radius = layout.get("match_radius_mm", 40.0) * MM
    objects = layout["objects"]
    claims = {}
    expected = []
    auto, match_info = [], {}
    for oi, obj in enumerate(objects):
        if not any(k in obj for k in ("uv_mm", "uv_m", "near_marker")):
            expected.append(None)
            auto.append(oi)
            continue
        e = expected_uv(obj, frame)
        expected.append(e)
        match_info[oi] = {"mode": "position"}
        best = None
        for cl in clusters:
            d = np.min(np.linalg.norm(lo_uv + (cl["cells"] + 0.5) * cell - e, axis=1))
            if best is None or d < best[0]:
                best = (d, cl["id"])
        if best is None or best[0] > radius:
            # Fallback (only when nothing is within the radius): a ring-shaped cluster, e.g. a can whose lid sank
            # below the segmentation height, still claims an expected position inside its filled outline.
            for cl in clusters:
                c0 = cl["cells"].min(axis=0)
                box = np.zeros(cl["cells"].max(axis=0) - c0 + 1, bool)
                box[tuple((cl["cells"] - c0).T)] = True
                k = np.floor((e - lo_uv) / cell).astype(int) - c0
                if np.all(k >= 0) and np.all(k < box.shape) and ndimage.binary_fill_holes(box)[tuple(k)]:
                    best = (0.0, cl["id"])
                    match_info[oi]["inside_filled_outline"] = True
                    break
        if best is not None and best[0] <= radius:
            claims.setdefault(best[1], []).append(oi)
            clusters[best[1]]["assigned_to"].append(obj["name"])
    free = [cl for cl in clusters if not cl["assigned_to"]]
    max_cost = layout.get("auto_max_cost", 0.4)
    if auto and free:
        cost = np.zeros((len(auto), len(free)))
        geom = np.full((len(auto), len(free)), np.nan)
        geom_scale, geom_max = layout.get("geom_scale_mm", 5.0), layout.get("geom_max_mm", 4.0)
        for a, oi in enumerate(auto):
            ref_a = build_reference(objects[oi]["reference"], layout_dir)
            model = ref_a["model"]
            top, area = model.bounds[1, 2], ConvexHull(model.vertices[:, :2]).volume
            match_info[oi] = {"mode": "size+fit", "reference_height_mm": top / MM, "reference_topdown_area_mm2": area / MM ** 2}
            for b, cl in enumerate(free):
                cost[a, b] = abs(np.log(cl["peak_p995_mm"] * MM / top)) + 0.5 * abs(np.log(cl["area_mm2"] * MM ** 2 / area))
                if cost[a, b] <= max_cost:  # geometric tie-break: quick yaw-search fit on the cluster
                    Pc = pts[cells_selection(cl["cells"])[0]]
                    if len(Pc) >= 200:
                        centre = (lo_uv + (cl["cells"] + 0.5) * cell).mean(axis=0)
                        geom[a, b] = yaw_search(ref_a, Pc, centre, args, np.random.default_rng(args.seed))[0]
        ok = (cost <= max_cost) & (geom <= geom_max)
        total = np.where(ok, cost + np.nan_to_num(geom) / geom_scale, 1e3)
        # one "unmatched" option per object, so a poor pair never displaces good ones
        padded = np.hstack([total, np.full((len(auto), len(auto)), max_cost + geom_max / geom_scale)])
        for a in range(len(auto)):
            b = int(np.argmin(total[a]))
            match_info[auto[a]].update({"best_cluster": free[b]["id"], "best_size_cost": float(cost[a, b]),
                                        "best_fit_mm": float(geom[a, b]) if np.isfinite(geom[a, b]) else None,
                                        "max_cost": max_cost, "geom_max_mm": geom_max,
                                        "candidates": {str(free[j]["id"]): [float(cost[a, j]), float(geom[a, j])]
                                                       for j in np.flatnonzero(np.isfinite(geom[a]))}})
        for a, b in zip(*linear_sum_assignment(padded)):
            if b >= len(free):
                continue
            oi, cl = auto[a], free[b]
            match_info[oi].update({"cluster": cl["id"], "size_cost": float(cost[a, b]), "fit_mm": float(geom[a, b])})
            if ok[a, b]:
                claims[cl["id"]] = [oi]
                cl["assigned_to"].append(objects[oi]["name"])
                expected[oi] = np.array(cl["centroid_uv_mm"]) * MM
    for oi in auto:
        match_info.setdefault(oi, {"mode": "size", "note": "no free cluster"})
    obj_cells = {}
    for cid, ois in claims.items():
        cells = clusters[cid]["cells"]
        cuv = lo_uv + (cells + 0.5) * cell
        if len(ois) == 1:
            obj_cells[ois[0]] = (cells, cid, False)
        else:
            owner = np.argmin(np.stack([np.linalg.norm(cuv - expected[o], axis=1) for o in ois]), axis=0)
            for k, o in enumerate(ois):
                obj_cells[o] = (cells[owner == k], cid, True)

    # ---- shared structures
    recon = Surface(mesh, pts, fidx)
    centroids = mesh.triangles_center
    cent_hs = centroids[:, 2] - (centroids[:, :2] @ plane[:2] + plane[2])
    cij = np.clip(np.floor((centroids[:, :2] - lo_uv) / cell).astype(int), 0, shape - 1)
    clin = cij[:, 0] * shape[1] + cij[:, 1]
    owner = np.full(shape, -1)
    for o, (cells_o, _, _) in obj_cells.items():
        m_o = np.zeros(shape, bool)
        m_o[cells_o[:, 0], cells_o[:, 1]] = True
        owner[ndimage.binary_dilation(m_o, structure=np.ones((3, 3))) & (owner == -1)] = o
    cams = load_cameras(args.model) if not args.no_visibility else []
    occ_pool = above  # object-height geometry can occlude; the board itself cannot occlude points above it
    timings["setup_s"] = time.time() - t0 - sum(timings.values())

    results = []
    plots = []
    for oi, obj in enumerate(objects):
        to = time.time()
        res = {"name": obj["name"], "reference": obj["reference"], "align": obj.get("align", "yaw"),
               "expected_uv_mm": (expected[oi] / MM).tolist() if expected[oi] is not None else None,
               "match": match_info.get(oi)}
        if oi not in obj_cells or len(obj_cells[oi][0]) == 0:
            res["status"] = "not detected"
            results.append(res)
            continue
        cells, cid, shared = obj_cells[oi]
        res["cluster_id"] = cid
        res["status"] = "detected (split from a shared cluster)" if shared else "detected"
        sel, in_cells = cells_selection(cells)
        P = pts[sel]
        if len(P) < 200:
            res["status"] = "too few samples"
            results.append(res)
            continue
        spec = dict(obj["reference"])
        spec.setdefault("align", obj.get("align", "yaw"))
        ref = build_reference(spec, layout_dir)
        centre_uv = (lo_uv + (cells + 0.5) * cell).mean(axis=0)
        T, ainfo, (rp, rf, rtree) = align(ref, P, centre_uv, args, rng)
        stage = {"align_s": time.time() - to}
        res["alignment"] = ainfo
        res["initial_centre_uv_mm"] = (centre_uv / MM).tolist()

        # reconstruction samples in the object's neighbourhood (model-frame bounding box grown)
        lo, hi = ref["model"].bounds
        neigh = args.neighbourhood_mm * MM
        Pm = apply(inv(T), P)
        near = np.all((Pm >= lo - neigh) & (Pm <= hi + neigh), axis=1)
        idx_obj = idx_all = np.flatnonzero(sel)[near]
        if len(idx_obj) > args.max_object_samples:
            idx_obj = np.sort(rng.choice(idx_obj, args.max_object_samples, replace=False))
        Xr, Nr = pts[idx_obj], nrm[idx_obj]
        n = len(Xr)

        # reference samples on the visible surface, equal count
        ref_b = ref["model"].copy()
        ref_b.apply_transform(T)
        ref_surface = Surface(ref_b, apply(T, rp), rf)
        self_w = to_world(frame, ref_surface.points)
        occluders = to_world(frame, pts[occ_pool & ~in_cells]) if cams else None
        m, seed_k, Xg = 2 * n + 1000, args.seed + 1 + oi, None
        for attempt in range(6):
            q, qf = trimesh.sample.sample_surface(ref_b, m, seed=seed_k)
            qn = ref_b.face_normals[qf]
            ok = q[:, 2] > contact
            vis_frac = None
            if cams:
                vis, views = visibility(to_world(frame, q[ok]), qn[ok] @ frame["R"], self_w, occluders, cams,
                                        args.vis_scale, args.vis_tol_mm * MM, args.min_views)
                vis_frac = float(vis.mean())
                okk = np.flatnonzero(ok)
                ok[okk[~vis]] = False
            if ok.sum() >= n:
                take = np.flatnonzero(ok)[:n]
                Xg, Ng = q[take], qn[take]
                break
            m = int(m * 1.5 * n / max(ok.sum(), 1)) + 1000
        stage["reference_samples_and_visibility_s"] = time.time() - to - sum(stage.values())
        if Xg is None:
            res["status"] = "no visible reference surface"
            results.append(res)
            continue

        d_rg, cp_rg, f_rg = ref_surface.closest(Xr)
        sign = np.sign(np.einsum("ij,ij->i", Xr - cp_rg, ref_b.face_normals[f_rg]))
        d_gr, _, f_gr = recon.closest(Xg)
        nc_rg = np.abs(np.einsum("ij,ij->i", Nr, ref_b.face_normals[f_rg]))
        nc_gr = np.abs(np.einsum("ij,ij->i", Ng, mesh.face_normals[f_gr]))
        fs = {}
        for tau in args.fscore_mm:
            p_ = float(np.mean(d_rg <= tau * MM))
            r_ = float(np.mean(d_gr <= tau * MM))
            fs[str(tau)] = {"precision": p_, "recall": r_, "fscore": 2 * p_ * r_ / (p_ + r_) if p_ + r_ > 0 else 0.0}
        stage["distances_s"] = time.time() - to - sum(stage.values())
        T_canon = T @ ref["T_rest"]
        res["metrics"] = {
            "samples_each": n, "object_samples_before_cap": int(len(idx_all)),
            "chamfer_mm": float((d_rg.mean() + d_gr.mean()) / 2 / MM),
            "recon_to_ref_mean_mm": float(d_rg.mean() / MM), "ref_to_recon_mean_mm": float(d_gr.mean() / MM),
            "recon_to_ref_median_mm": float(np.median(d_rg) / MM), "ref_to_recon_median_mm": float(np.median(d_gr) / MM),
            "recon_to_ref_signed_mean_mm": float(np.mean(sign * d_rg) / MM),
            "fscore": fs,
            "normal_consistency": float((nc_rg.mean() + nc_gr.mean()) / 2),
            "normal_consistency_recon_to_ref": float(nc_rg.mean()), "normal_consistency_ref_to_recon": float(nc_gr.mean()),
            "reference_visible_fraction_above_contact": vis_frac,
            "floating": floating_fraction(mesh, centroids, cent_hs, T, lo, hi, neigh, contact,
                                          (owner.ravel()[clin] >= 0) & (owner.ravel()[clin] != oi)),
        }
        res["dimensions"] = dimensions(ref, apply(inv(T_canon), pts[idx_all]))  # all samples, not the capped subset
        stage["floating_and_dimensions_s"] = time.time() - to - sum(stage.values())
        res["timing_s"] = time.time() - to
        res["timing_stages_s"] = stage
        results.append(res)
        footprint = ref_surface.points[:, :2]
        pk = rng.choice(n, min(n, 150_000), replace=False)
        plots.append((obj["name"], Xr[pk], (sign * d_rg)[pk], footprint[ConvexHull(footprint).vertices], res))

    # ---- outputs
    args.out_dir.mkdir(parents=True)
    timings["total_s"] = time.time() - t0
    out = {
        "inputs": {"mesh": str(args.mesh), "scale_json": str(args.scale_json), "model": str(args.model),
                   "layout": str(args.layout), "layout_content": layout, "faces": int(len(mesh.faces))},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "board_frame": {"origin_world_m": frame["origin"], "axes_world_rows_u_v_normal": frame["R"],
                        "u_anchor": frame["u_anchor"], "synthesized_markers": frame["synthesized_markers"],
                        "marker_centres_uv_mm": {k: v / MM for k, v in frame["marker_uv"].items()},
                        "object_on_board_svd_frame_det": frame["board_frame_svd_det"],
                        "note": "Layout positions are in this frame: origin = mean of the 16 marker corners, +u from marker 0 "
                                "toward marker 2, +v = normal x u, +h toward the cameras."},
        "reconstructed_board": board_fit,
        "clusters": [{k: v for k, v in c.items() if k not in ("cells", "label")} for c in clusters],
        "scorer_version": SCORER_VERSION,
        "objects": results,
        "timings_s": timings,
    }
    (args.out_dir / "score_objects.json").write_text(json.dumps(jsonable(out), indent=2) + "\n")
    plot(args, out, outline, frame, clusters, labels, keep_label, lo_uv, cell, expected, objects, plots)
    summary = [{"name": r["name"], "status": r["status"],
                "chamfer_mm": r.get("metrics", {}).get("chamfer_mm"),
                "dims": {k: v for k, v in (r.get("dimensions") or {}).items()
                         if k in ("diameter_mm", "height_mm", "extents_mm")}} for r in results]
    print(json.dumps(jsonable({"objects": summary, "timings_s": timings}), indent=2))


def plot(args, out, outline, frame, clusters, labels, keep_label, lo_uv, cell, expected, objects, plots):
    n = 1 + len(plots)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    ax = axes[0]
    img = np.where(keep_label[labels], labels, 0).astype(float)
    img[img == 0] = np.nan
    ext = [lo_uv[0] / MM, (lo_uv[0] + labels.shape[0] * cell) / MM, lo_uv[1] / MM, (lo_uv[1] + labels.shape[1] * cell) / MM]
    ax.imshow(img.T, origin="lower", extent=ext, cmap="tab20", interpolation="nearest")
    closed = np.vstack([outline, outline[:1]]) / MM
    ax.plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    for k, m in frame["marker_uv"].items():
        ax.text(m[0] / MM, m[1] / MM, f"M{k}", ha="center", va="center", fontsize=8, color="0.4")
    for c in clusters:
        ax.text(*c["centroid_uv_mm"], f"c{c['id']}", fontsize=7, ha="center")
    for e, o, r in zip(expected, objects, out["objects"]):
        if e is None:
            continue
        ax.plot(e[0] / MM, e[1] / MM, "kx" if r["status"].startswith("detected") else "rx", ms=6)
        ax.annotate(o["name"], (e[0] / MM, e[1] / MM), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title("clusters (c#), expected positions (x; red = not detected)", fontsize=9)
    ax.set_xlabel("board u (mm)")
    ax.set_ylabel("board v (mm)")
    sc = None
    for ax, (name, X, sd, fp, res) in zip(axes[1:], plots):
        order = np.argsort(X[:, 2])
        sc = ax.scatter(X[order, 0] / MM, X[order, 1] / MM, c=sd[order] / MM, s=0.5, cmap="coolwarm",
                        vmin=-args.clim_mm, vmax=args.clim_mm, rasterized=True)
        f = np.vstack([fp, fp[:1]]) / MM
        ax.plot(f[:, 0], f[:, 1], "k--", lw=0.8)
        ax.set_aspect("equal")
        m = res["metrics"]
        ax.set_title(f"{name}: CD {m['chamfer_mm']:.2f} mm, F@2 {m['fscore'].get('2.0', m['fscore'].get('2', {})).get('fscore', float('nan')):.2f}",
                     fontsize=9)
        ax.set_xlabel("board u (mm)")
    for ax in axes[n:]:
        ax.axis("off")
    if sc is not None:
        fig.colorbar(sc, ax=list(axes[1:n]), label="signed distance to reference (mm, + outside), top-down", shrink=0.8)
    fig.savefig(args.out_dir / "score_objects.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("scale_json", type=Path)
    parser.add_argument("model", type=Path, help="metric COLMAP sparse model (camera side of the plane, visibility)")
    parser.add_argument("layout", type=Path, help="layout JSON: objects with name, position and reference")
    parser.add_argument("out_dir", type=Path, help="new output folder (refuses to overwrite)")
    parser.add_argument("--samples", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-height-mm", type=float, default=2.0,
                        help="segmentation height threshold above the reconstructed board (floor; see --noise-k)")
    parser.add_argument("--noise-k", type=float, default=1.5,
                        help="segmentation threshold = max(--min-height-mm, k x reconstructed-board RMS); peaks need +2 mm")
    parser.add_argument("--max-height-mm", type=float, default=400.0)
    parser.add_argument("--contact-mm", type=float, default=3.0, help="surface below this height is excluded from scoring")
    parser.add_argument("--region-margin-mm", type=float, default=30.0, help="segment within the marker hull grown by this")
    parser.add_argument("--cell-mm", type=float, default=2.0)
    parser.add_argument("--min-cell-samples", type=int, default=2)
    parser.add_argument("--min-area-mm2", type=float, default=100.0)
    parser.add_argument("--board-band-mm", type=float, default=20.0, help="samples within this of the marker plane fit the board")
    parser.add_argument("--ground-mm", type=float, default=10.0,
                        help="segment only 3D components reaching within this of the board (drops floaters)")
    parser.add_argument("--no-floater-filter", action="store_true")
    parser.add_argument("--min-peak-mm", type=float, default=6.0, help="drop clusters lower than this (board noise)")
    parser.add_argument("--yaw-step-deg", type=float, default=5.0)
    parser.add_argument("--icp-iters", type=int, default=60)
    parser.add_argument("--icp-points", type=int, default=60_000, help="reconstruction samples used by the final ICP")
    parser.add_argument("--trim-floor-mm", type=float, default=1.5, help="ICP correspondence trim never below this")
    parser.add_argument("--ref-density", type=float, default=10.0, help="dense reference samples per mm^2")
    parser.add_argument("--neighbourhood-mm", type=float, default=10.0)
    parser.add_argument("--max-object-samples", type=int, default=500_000)
    parser.add_argument("--fscore-mm", type=float, nargs="+", default=[2.0, 5.0])
    parser.add_argument("--no-visibility", action="store_true", help="skip the camera visibility mask")
    parser.add_argument("--vis-scale", type=float, default=0.5, help="z-buffer resolution relative to the images")
    parser.add_argument("--vis-tol-mm", type=float, default=3.0)
    parser.add_argument("--min-views", type=int, default=1)
    parser.add_argument("--clim-mm", type=float, default=5.0)
    score(parser.parse_args())
