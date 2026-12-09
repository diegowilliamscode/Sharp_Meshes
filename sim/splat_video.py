"""Grasp episodes rendered inside the scene's 3D Gaussian splat, optionally with the reconstructed mesh overlaid.

MuJoCo runs the physics: the true objects, as in transfer.py, with grasps planned on the reconstruction. Nothing is
drawn by MuJoCo. The picture is the trained 3DGS of the same pass, brought into the table frame. Each object's
Gaussians follow its simulated body, so the real ball, can, box and lighter are what move.

Depth-correct compositing. Opaque geometry is rasterized first, and the splat stops accumulating at that depth.
The opaque layer has three parts:
  - the gripper;
  - a board plane 3 mm below the paper, which fills the spot an object leaves;
  - a solid backing inside each object: its true shape in the object's mean colour. The splat only covers the
    surfaces the cameras saw, so this fills holes where a tipped or lifted object shows its unseen underside.
    Splats up to --backing-tol behind the backing still count, so the object's own surface texture is kept.
With --mesh, a second video overlays the reconstructed mesh, fading in and out like pilot/splat_mesh_overlay.py.
Its object parts move with the bodies.

Runs on a GPU pod (sim/cluster/job_splat_video.yaml). It is heavy, so don't run it on a laptop. --frames renders
a few frames as PNGs for checking.
  python sim/splat_video.py <assets> <pass> <splat.ply> <sparse model> <scale.json> <out.mp4> \
      --layout-dir <dir with refs/> --properties <properties.json> --true-poses <true_poses.json> \
      [--mesh scene_dense_mesh.ply] [--image frame_001000.png] [--pullback 0.14] [--raise-m 0.06]

Known limit: lighting and shadows are baked into the splat, so an object's shadow stays on the table when it is
lifted.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "pilot"))
C0 = 0.28209479177387814
CAPTION_H = 58
LIGHT = -np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])


def to_table(g, R, origin, plane, crop_m):
    """Metric COLMAP splats -> table frame (board frame, heights above the fitted board plane)."""
    xyz = (g["xyz"] - origin) @ R.T
    xyz[:, 2] -= xyz[:, :2] @ plane[:2] + plane[2]  # plane tilt is 0.2 deg: shift centres, leave shapes
    keep = (np.abs(xyz[:, 0]) < crop_m) & (np.abs(xyz[:, 1]) < crop_m) & (xyz[:, 2] > -0.03) & (xyz[:, 2] < 0.3)
    return dict(g, xyz=xyz, R=R[None] @ g["R"], Rn=g["Rn"] @ R.T), keep  # SH: dirs_world = dirs_table @ R


def footprint_sd(points_xy, xy):
    """Signed distance (m) of xy to the convex hull of points_xy; negative inside."""
    from scipy.spatial import ConvexHull
    eq = ConvexHull(points_xy).equations
    return np.max(xy @ eq[:, :2].T + eq[:, 2], axis=1)


def object_membership(xyz, truth, side_mm=6.0, contact_mm=1.0, under_mm=2.0):
    """Index of the true object each point belongs to: -1 = scene, -2 = filler. Above the table: within side_mm of
    the object's footprint (convex hull of its true surface at its true pose) and below its top + 10 mm. Filler: at
    and below table level inside the footprint shrunk by under_mm. That is ground the cameras never saw, which the
    splat fills with object-coloured blobs; they are dropped, since they would hang under a lifted object or stay
    behind as a ghost."""
    owner = np.full(len(xyz), -1, dtype=np.int8)
    for k, o in enumerate(truth):
        p = o["plan_points"]
        sd = footprint_sd(p[:, :2], xyz[:, :2])
        side = (sd <= side_mm / 1000) & (xyz[:, 2] > contact_mm / 1000) & (xyz[:, 2] < p[:, 2].max() + 0.01)
        under = (sd <= -under_mm / 1000) & (xyz[:, 2] <= contact_mm / 1000)
        owner[side & (owner == -1)] = k
        owner[under & (owner == -1)] = -2
    return owner


def choose_view(rec, frame, obj_xy, elev_deg=33.0):
    """Training view for --image auto: looks down about elev_deg, has the objects near the image centre, and sees
    the row of objects side on (camera offset perpendicular to the layout's principal axis)."""
    c = obj_xy.mean(0)
    axis = np.linalg.eigh(np.cov((obj_xy - c).T))[1][:, -1]
    best = None
    for im in rec.images.values():
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R0, t0 = np.array(T.rotation.matrix()), np.array(T.translation)
        Rc, tc = R0 @ frame["R"].T, R0 @ frame["origin"] + t0
        C, fwd = -Rc.T @ tc, Rc.T @ np.array([0, 0, 1.0])
        pc = Rc @ np.array([c[0], c[1], 0.02]) + tc
        if pc[2] <= 0:
            continue
        cam = rec.cameras[im.camera_id]
        f = cam.params[0]
        off = math.hypot(f * pc[0] / pc[2] / (cam.width / 2), f * pc[1] / pc[2] / (cam.height / 2))
        h = (C[:2] - c) / (np.linalg.norm(C[:2] - c) + 1e-9)
        side = math.degrees(math.asin(min(1.0, abs(float(h @ axis)))))
        score = abs(math.degrees(math.asin(-fwd[2])) - elev_deg) + 0.5 * side + 40 * off
        if best is None or score < best[0]:
            best = (score, im.name)
    return best[1]


def camera_from_image(rec, frame, plane, name, width, pullback, raise_m):
    im = next(i for i in rec.images.values() if i.name.endswith(name))
    cam = rec.cameras[im.camera_id]
    T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    R0, t0 = np.array(T.rotation.matrix()), np.array(T.translation)
    Rc = R0 @ frame["R"].T  # cam_from_table: x_cam = Rc x_table + tc
    tc = R0 @ frame["origin"] + t0 + Rc @ np.array([0, 0, plane[2]])
    C = -Rc.T @ tc - pullback * (Rc.T @ np.array([0, 0, 1.0])) + np.array([0, 0, raise_m])
    tc = -Rc @ C
    s = width / cam.width
    H = int(round(cam.height * s / 2)) * 2
    f = cam.params[1] if cam.model.name in ("PINHOLE", "OPENCV", "FULL_OPENCV") else cam.params[0]
    K = np.array([[f * s, 0, width / 2], [0, f * s, H / 2], [0, 0, 1]])
    return Rc, tc, K, width, H


def geom_mesh(model, gid):
    """trimesh of a MuJoCo geom in its own frame."""
    import mujoco
    import trimesh
    t, size = model.geom_type[gid], model.geom_size[gid]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=64)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size[:3])
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[gid]
        v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
        f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
        return trimesh.Trimesh(model.mesh_vert[v0:v0 + nv].copy(), model.mesh_face[f0:f0 + nf].copy(), process=False)
    return None


class Recorder:
    """Stands in for a mujoco.Renderer in grasp_sim.run_episode: records body and geom poses, renders nothing."""

    def __init__(self, body_ids, geom_ids):
        self.body_ids, self.geom_ids, self.snap = body_ids, geom_ids, None

    def update_scene(self, data, camera=None, scene_option=None):
        self.snap = {"pos": data.xpos[self.body_ids].copy(), "mat": data.xmat[self.body_ids].reshape(-1, 3, 3).copy(),
                     "gpos": data.geom_xpos[self.geom_ids].copy(),
                     "gmat": data.geom_xmat[self.geom_ids].reshape(-1, 3, 3).copy()}

    def render(self):
        return self.snap


def shade(normals_cam, fbuf, base):
    """Per-pixel colour for rasterized faces: headlight + one key light, as in splat_mesh_overlay.mesh_shade."""
    n = normals_cam[np.clip(fbuf, 0, None)]
    n = n * np.where(n[..., 2:3] > 0, -1, 1)
    light = 0.35 + 0.45 * np.clip(-n[..., 2], 0, 1) + 0.25 * np.clip(n @ LIGHT, 0, 1)
    return np.clip(light[..., None] * base[np.clip(fbuf, 0, None)], 0, 1)


def caption_bar(W, lines, warn):
    from PIL import Image, ImageDraw, ImageFont
    font = None
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(f, 20)
            break
        except OSError:
            pass
    if font is None:
        try:
            font = ImageFont.load_default(size=20)
        except TypeError:
            font = ImageFont.load_default()
    im = Image.new("RGB", (W, CAPTION_H), (20, 33, 61))
    d = ImageDraw.Draw(im)
    d.text((12, 6), lines[0], fill=(247, 245, 240), font=font)
    d.text((12, 31), lines[1], fill=(255, 190, 120) if warn else (200, 210, 225), font=font)
    return np.asarray(im), font


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", type=Path, help="segmentation of the mesh the grasps are planned on")
    ap.add_argument("pass_name")
    ap.add_argument("splat", type=Path)
    ap.add_argument("model", type=Path, help="COLMAP sparse model the splat was trained on")
    ap.add_argument("scale_json", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layout-dir", type=Path, required=True, help="folder with the layout's refs/ (true shapes)")
    ap.add_argument("--properties", type=Path, required=True)
    ap.add_argument("--true-poses", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, help="reconstructed mesh to overlay (writes <out>_mesh.mp4 too)")
    ap.add_argument("--mesh-faces", type=int, default=200_000, help="decimate the overlay mesh to about this many")
    ap.add_argument("--mesh-period", type=float, default=4.0, help="seconds per mesh fade in/out cycle")
    ap.add_argument("--image", default="auto", help="training view to render from, or auto")
    ap.add_argument("--pullback", type=float, default=0.14)
    ap.add_argument("--raise-m", type=float, default=0.06)
    ap.add_argument("--label", default=None)
    ap.add_argument("--focus", default="auto", help="object shown with both plans; auto = largest transfer effect")
    ap.add_argument("--clips", default="recon,control,others")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--crop", type=float, default=0.3)
    ap.add_argument("--backing-tol", type=float, default=0.008, help="m of splat kept behind an object's backing")
    ap.add_argument("--no-backing", action="store_true")
    ap.add_argument("--frames", default="", help="check run: render only these frame indices, as PNGs")
    args = ap.parse_args()

    import mujoco
    import torch
    import trimesh
    from PIL import Image, ImageDraw
    import grasp_sim as gs
    from load_splat import load_metric_splats
    from render_meshes import rasterize
    from score_objects import layout_frame
    from splat_mesh_overlay import DEV, Splats

    out_mesh = args.out.with_name(args.out.stem + "_mesh.mp4") if args.mesh else None
    if not args.frames:
        for o in (args.out, out_mesh):
            if o is not None and o.exists():
                raise SystemExit(f"refusing to overwrite {o}")
    t_start = time.time()
    frame = layout_frame(args.scale_json, args.model)
    plane = np.asarray(json.loads((args.assets / "objects.json").read_text())["plane_h_eq_a_u_b_v_c"])
    g, rec = load_metric_splats(str(args.splat), str(args.model))
    gt, keep = to_table(g, frame["R"], frame["origin"], plane, args.crop)

    # ---------------------------------------------------------------- physics: true objects, plans on the reconstruction
    props = json.loads(args.properties.read_text())
    poses = json.loads(args.true_poses.read_text())["passes"][args.pass_name]
    work = args.out.parent / (args.out.stem + "_work")
    truth = gs.truth_objects(poses, props, args.layout_dir, work / "truth")
    recon = gs.recon_objects(args.assets, props)
    model, data, fr = gs.make_model(truth)
    tn, rn = [o["name"] for o in truth], [o["name"] for o in recon]
    body_ids = [model.body(n).id for n in tn]
    grip = model.body("gripper").id
    grip_geoms = [gi for gi in range(model.ngeom) if model.body_rootid[model.geom_bodyid[gi]] == grip]
    obj_geoms = [gi for gi in range(model.ngeom) if model.geom_bodyid[gi] in body_ids]
    geom_ids = grip_geoms + obj_geoms
    rec_cb = Recorder(body_ids, geom_ids)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    p0, m0 = data.xpos[body_ids].copy(), data.xmat[body_ids].reshape(-1, 3, 3).copy()

    def plan_for(objs, names, n):
        j = names.index(n)
        return gs.plan(objs[j], [x for k, x in enumerate(objs) if k != j])

    label, f = args.label or args.pass_name, args.focus
    if f == "auto":  # physics only: the recon-plan grasp that disturbs a neighbour, fails, or differs most from control
        best = None
        for n in tn:
            if n not in rn:
                continue
            pr, pt = plan_for(recon, rn, n), plan_for(truth, tn, n)
            if not pr["feasible"]:
                continue
            gs.set_conditions(model, fr)
            r = gs.run_episode(model, data, tn.index(n), truth, pr)
            dyaw = abs((math.degrees(pr["yaw"] - pt["yaw"]) + 90) % 180 - 90)
            score = 1000 * (r["max_neighbour_displacement_m"] > 0.01) + 500 * (not r["success"]) + dyaw
            print(f"focus candidate {n}: moved {r['max_neighbour_displacement_m'] * 1000:.1f} mm, "
                  f"success {r['success']}, yaw vs control {dyaw:.0f} deg", flush=True)
            if best is None or score > best[0]:
                best = (score, n)
        f = best[1]
        print("focus:", f, flush=True)
    nice = lambda n: n.replace("_", " ")  # noqa: E731
    clips = []
    for c in args.clips.split(","):
        if c == "recon":
            clips.append((f, plan_for(recon, rn, f), f"{label}: {nice(f)} - grasp planned on the reconstruction"))
        elif c == "control":
            clips.append((f, plan_for(truth, tn, f), f"{label}: {nice(f)} - control: planned on the true object"))
        elif c == "others":
            clips += [(n, plan_for(recon, rn, n), f"{label}: {nice(n)} - grasp planned on the reconstruction")
                      for n in tn if n != f and n in rn]
    image = args.image if args.image != "auto" else choose_view(rec, frame, np.array([o["pose"]["xy_m"] for o in truth]))
    print("view:", image, flush=True)
    Rc, tc, K, W, H = camera_from_image(rec, frame, plane, image, args.width, args.pullback, args.raise_m)
    snaps, clip_of, bars = [], [], []
    for ci, (n, pl, text) in enumerate(clips):
        gs.set_conditions(model, fr)
        s = []
        r = gs.run_episode(model, data, tn.index(n), truth, pl, rec_cb, None, None, s, fps=args.fps)
        moved = r["max_neighbour_displacement_m"] * 1000
        sub = (f"{'lifted' if r['success'] else 'NOT lifted'}, rise {r['rise_m'] * 1000:.0f} mm;  "
               f"largest move of another object {moved:.0f} mm")
        bar, font = caption_bar(W, [text, sub], moved > 10)
        bars.append(bar)
        snaps += s
        clip_of += [ci] * len(s)
        print(f"clip {ci}: {text} | {sub} | {len(s)} frames", flush=True)

    # ---------------------------------------------------------------- splats: ownership, near-camera floaters
    owner_np = object_membership(gt["xyz"][keep], truth)
    print("Gaussians kept", int(keep.sum()), "per object", {n: int((owner_np == k).sum()) for k, n in enumerate(tn)},
          flush=True)
    sp = Splats(gt, keep)
    xyz0, cov0 = sp.xyz.clone(), sp.cov.clone()
    owner = torch.tensor(owner_np.astype(np.int64), device=DEV)
    groups = [torch.nonzero(owner == k)[:, 0] for k in range(len(tn))]
    sp.dir_rot = torch.eye(3, device=DEV).repeat(len(xyz0), 1, 1)
    zc = xyz0 @ torch.tensor(Rc, dtype=torch.float32, device=DEV).T + torch.tensor(tc, dtype=torch.float32, device=DEV)
    near = (zc[:, 2] < args.pullback + 0.05) & (owner == -1)  # never constrained from this side of the training view
    sp.op[near] = 0
    sp.op[owner == -2] = 0
    p0t = torch.tensor(p0, dtype=torch.float32, device=DEV)
    m0t = torch.tensor(m0, dtype=torch.float32, device=DEV)

    # ---------------------------------------------------------------- opaque layer: gripper, object backings, board
    from scipy.spatial import ConvexHull
    corners = np.concatenate([np.array(v) for v in json.loads(args.scale_json.read_text())["marker_corners_m"].values()])
    cxy = ((corners - frame["origin"]) @ frame["R"].T)[:, :2]
    hull = cxy[ConvexHull(cxy).vertices]
    hull = hull + 0.005 * (hull - hull.mean(0)) / np.linalg.norm(hull - hull.mean(0), axis=1, keepdims=True)

    def rendered_colour(prem, acc, pts):
        """Median rendered colour at table-frame points (z = 0) where the splat is opaque."""
        uvw = (np.column_stack([pts, np.zeros(len(pts))]) @ Rc.T + tc) @ K.T
        uv = np.round(uvw[:, :2] / uvw[:, 2:3]).astype(int)
        ok = (uvw[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv = uv[ok]
        a = acc[uv[:, 1], uv[:, 0]]
        c = prem[uv[:, 1], uv[:, 0]][a > 0.97] / a[a > 0.97, None]
        return np.median(c, axis=0) if len(c) > 20 else None
    prem0, _, acc0 = sp.render(Rc, tc, K, W, H, (0.0, 0.0, 0.0))  # all objects at rest
    gx, gy = np.meshgrid(np.arange(-0.4, 0.4, 0.004), np.arange(-0.4, 0.4, 0.004))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    sd_hull = footprint_sd(hull, grid)
    clear = np.min([footprint_sd(o["plan_points"][:, :2], grid) for o in truth], axis=0) > 0.015
    # "behind the board": beyond its far edge as seen from the camera, where the training views saw the table well
    fwd = (Rc.T @ np.array([0, 0, 1.0]))[:2]
    fwd /= np.linalg.norm(fwd)
    centre = hull.mean(0)
    far_edge = np.max((hull - centre) @ fwd)

    def behind(xy):
        return (xy - centre) @ fwd > far_edge + 0.02
    board_rgb = rendered_colour(prem0, acc0, grid[(sd_hull < -0.015) & clear])
    table_rgb = rendered_colour(prem0, acc0, grid[(sd_hull > 0.04) & (sd_hull < 0.10) & behind(grid)])
    board_rgb = np.array([0.9, 0.9, 0.88]) if board_rgb is None else board_rgb
    table_rgb = np.array([0.15, 0.15, 0.16]) if table_rgb is None else table_rgb
    # in front of and beside the board there is only table, badly constrained from a pulled-back view (smeared
    # streaks and floaters): drop it and let a flat plane in the table's measured colour stand in. Behind the board
    # (table, wall) the splat is well observed and kept.
    xyz_np = xyz0.cpu().numpy()
    tabletop = torch.tensor((owner_np == -1) & (footprint_sd(hull, xyz_np[:, :2]) > 0.04) & ~behind(xyz_np[:, :2]),
                            device=DEV)
    sp.op[tabletop] = 0
    print(f"dropped {int(near.sum())} near-camera, {int((owner == -2).sum())} filler and {int(tabletop.sum())} "
          f"tabletop Gaussians", flush=True)
    dc = np.clip(C0 * gt["sh"][keep][:, 0] + 0.5, 0, 1)
    opw = gt["opacity"][keep]
    obj_colour = [np.average(dc[owner_np == k], axis=0, weights=opw[owner_np == k]) if (owner_np == k).any()
                  else np.array([0.5, 0.5, 0.5]) for k in range(len(tn))]
    local = {gi: geom_mesh(model, gi) for gi in geom_ids}
    opaque_parts = []  # (geom index into geom_ids or None, mesh, rgb, tolerance)
    for j, gi in enumerate(geom_ids):
        if local[gi] is None:
            continue
        if gi in grip_geoms:
            opaque_parts.append((j, local[gi], model.geom_rgba[gi][:3], 0.0))
        elif not args.no_backing:
            k = body_ids.index(model.geom_bodyid[gi])
            opaque_parts.append((j, local[gi], obj_colour[k], args.backing_tol))
    board = trimesh.Trimesh(np.column_stack([hull, np.full(len(hull), -0.003)]),
                            np.array([[0, i, i + 1] for i in range(1, len(hull) - 1)]), process=False)
    n_t = 61  # tessellated 5 cm grid over 3 m: the rasterizer near-clips whole triangles
    tx, ty = np.meshgrid(np.linspace(-1.5, 1.5, n_t), np.linspace(-1.5, 1.5, n_t), indexing="ij")
    q = (np.arange(n_t - 1)[:, None] * n_t + np.arange(n_t - 1)[None]).ravel()
    table = trimesh.Trimesh(np.column_stack([tx.ravel(), ty.ravel(), np.full(n_t * n_t, -0.004)]),
                            np.concatenate([np.column_stack([q, q + n_t, q + 1]), np.column_stack([q + 1, q + n_t, q + n_t + 1])]),
                            process=False)
    # paper under each object (dropped filler): its true footprint + 2 mm, even where it overhangs the marker hull
    spots = []
    for o in truth:
        pxy = o["plan_points"][:, :2]
        hv = pxy[ConvexHull(pxy).vertices]
        hv = hv + 0.002 * (hv - hv.mean(0)) / np.linalg.norm(hv - hv.mean(0), axis=1, keepdims=True)
        spots.append(trimesh.Trimesh(np.column_stack([hv, np.full(len(hv), -0.0025)]),
                                     np.array([[0, i, i + 1] for i in range(1, len(hv) - 1)]), process=False))
    print("board colour", np.round(board_rgb, 3), "table colour", np.round(table_rgb, 3), "object colours",
          {n: np.round(c, 2) for n, c in zip(tn, obj_colour)}, flush=True)

    # ---------------------------------------------------------------- overlay mesh (reconstruction), split by object
    mesh_static = mesh_obj = None
    if args.mesh:
        from score_objects import to_board
        raw = trimesh.load(args.mesh, force="mesh", process=False)
        v = to_board(frame, raw.vertices)
        v[:, 2] -= v[:, :2] @ plane[:2] + plane[2]
        inside = (footprint_sd(hull, v[:, :2]) < 0.03) & (v[:, 2] > -0.01) & (v[:, 2] < 0.15)
        m = trimesh.Trimesh(v, raw.faces[inside[raw.faces].all(1)], process=False)
        m.remove_unreferenced_vertices()
        if len(m.faces) > args.mesh_faces:
            try:
                m = m.simplify_quadric_decimation(face_count=args.mesh_faces)
            except Exception as ex:  # noqa: BLE001
                print("decimation unavailable:", ex)
        fo = object_membership(m.triangles_center, truth)
        mesh_static = m.submesh([np.nonzero(fo == -1)[0]], append=True)
        mesh_obj = [(k, m.submesh([np.nonzero(fo == k)[0]], append=True)) for k in range(len(tn)) if (fo == k).any()]
        print(f"overlay mesh: {len(m.faces)} faces, static {len(mesh_static.faces)}, "
              f"objects {[(tn[k], len(x.faces)) for k, x in mesh_obj]}", flush=True)

    # ---------------------------------------------------------------- render
    frames = range(len(snaps)) if not args.frames else [int(x) for x in args.frames.split(",")]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def writer(path):
        return subprocess.Popen([ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{W}x{H + CAPTION_H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path)],
                                stdin=subprocess.PIPE)
    streams = [] if args.frames else [writer(args.out)] + ([writer(out_mesh)] if out_mesh else [])
    bg = np.array([0.97, 0.96, 0.94])
    tint = np.array([0.18, 0.44, 0.69])
    t0 = time.time()
    for n_done, fi in enumerate(frames):
        s = snaps[fi]
        # move each object's Gaussians with its body
        pt = torch.tensor(s["pos"], dtype=torch.float32, device=DEV)
        mt = torch.tensor(s["mat"], dtype=torch.float32, device=DEV)
        for k, ix in enumerate(groups):
            Rd = mt[k] @ m0t[k].T
            sp.xyz[ix] = (xyz0[ix] - p0t[k]) @ Rd.T + pt[k]
            sp.cov[ix] = Rd @ cov0[ix] @ Rd.T
            sp.dir_rot[ix] = Rd
        # opaque layer
        verts, faces, cols, tols, unlit, off = [], [], [], [], [], 0
        for j, lm, rgb, tol in opaque_parts:
            vw = lm.vertices @ s["gmat"][j].T + s["gpos"][j]
            verts.append(vw); faces.append(lm.faces + off); off += len(vw)
            cols.append(np.repeat([rgb], len(lm.faces), 0)); tols.append(np.full(len(lm.faces), tol))
            unlit.append(np.zeros(len(lm.faces), bool))
        for pm, pc in [(board, board_rgb), (table, table_rgb)] + [(sp_, board_rgb) for sp_ in spots]:  # unlit
            verts.append(pm.vertices); faces.append(pm.faces + off); off += len(pm.vertices)
            cols.append(np.repeat([pc], len(pm.faces), 0)); tols.append(np.zeros(len(pm.faces)))
            unlit.append(np.ones(len(pm.faces), bool))
        V, F = np.concatenate(verts), np.concatenate(faces)
        Vc = V @ Rc.T + tc
        zb, fb = rasterize(Vc, F, K, W, H)
        zb, fb = zb.reshape(H, W), fb.reshape(H, W)
        tri = Vc[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        hit = fb >= 0
        cols_all, fbc = np.concatenate(cols), np.clip(fb, 0, None)
        ocol = np.where(np.concatenate(unlit)[fbc][..., None], cols_all[fbc], shade(nrm, fb, cols_all))
        zlim = np.where(hit, zb + np.concatenate(tols)[np.clip(fb, 0, None)], np.inf)
        # splats in front of the opaque layer, then the layer (or background) behind them
        prem, _, acc = sp.render(Rc, tc, K, W, H, (0.0, 0.0, 0.0), zmax=zlim)
        base = prem + (1 - acc)[..., None] * np.where(hit[..., None], ocol, bg)
        outs = [base]
        if out_mesh is not None:
            Rd_np = [s["mat"][k] @ m0[k].T for k in range(len(tn))]
            mv = [mesh_static.vertices] + [(x.vertices - p0[k]) @ Rd_np[k].T + s["pos"][k] for k, x in mesh_obj]
            mf, o2 = [mesh_static.faces], len(mesh_static.vertices)
            for (k, x), vv in zip(mesh_obj, mv[1:]):
                mf.append(x.faces + o2); o2 += len(vv)
            MV, MF = np.concatenate(mv) @ Rc.T + tc, np.concatenate(mf)
            zm, fm = rasterize(MV, MF, K, W, H)
            zm, fm = zm.reshape(H, W), fm.reshape(H, W)
            mt_ = MV[MF]
            mn = np.cross(mt_[:, 1] - mt_[:, 0], mt_[:, 2] - mt_[:, 0])
            mn /= np.linalg.norm(mn, axis=1, keepdims=True) + 1e-12
            gripper_front = hit & (np.concatenate(tols)[np.clip(fb, 0, None)] == 0) & (zb < zm) & \
                (np.isin(np.clip(fb, 0, None), np.arange(sum(len(p[1].faces) for p in opaque_parts if p[3] == 0))))
            show = (fm >= 0) & ~gripper_front
            tsec = fi / args.fps
            a_m = 0.62 * (0.5 - 0.5 * math.cos(2 * math.pi * tsec / args.mesh_period))
            mcol = shade(mn, fm, np.repeat([tint * 1.6], len(MF), 0))
            a = np.where(show, a_m, 0.0)[..., None]
            outs.append(base * (1 - a) + mcol * a)
        for si, img in enumerate(outs):
            img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            if si == 1:  # mesh-opacity meter, as in the transparency video
                pil = Image.fromarray(img8)
                d = ImageDraw.Draw(pil)
                d.rounded_rectangle([W - 340, H - 46, W - 6, H - 6], radius=8, fill=(247, 245, 240))
                d.text((W - 330, H - 37), "OpenMVS mesh", fill=(20, 33, 61), font=font)
                d.rectangle([W - 190, H - 34, W - 14, H - 14], outline=(20, 33, 61), width=2)
                d.rectangle([W - 188, H - 32, W - 188 + int(172 * a_m / 0.62), H - 16], fill=(47, 111, 176))
                img8 = np.asarray(pil)
            img8 = np.concatenate([img8, bars[clip_of[fi]]], 0)
            if streams:
                streams[si].stdin.write(img8.tobytes())
            else:
                Image.fromarray(img8).save(args.out.with_name(f"{args.out.stem}{'_mesh' if si else ''}_f{fi:04d}.png"))
        if (n_done + 1) % 20 == 0 or args.frames:
            print(f"frame {n_done + 1}/{len(frames)}  {(time.time() - t0) / (n_done + 1):.2f} s/frame", flush=True)
    for st in streams:
        st.stdin.close()
        if st.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(f"done in {time.time() - t_start:.0f} s: {args.out}" + (f", {out_mesh}" if out_mesh else ""), flush=True)


if __name__ == "__main__":
    main()
