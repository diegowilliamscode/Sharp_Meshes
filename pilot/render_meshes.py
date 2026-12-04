"""Render shaded views of several metric meshes from the same camera, for side-by-side figures.

A small numpy z-buffer rasterizer (no OpenGL needed). Each view is either a real COLMAP
camera (--frame) or that camera orbited about the scale board's center (--orbit-deg),
which shows depth errors a frontal view hides. Faces are shaded gray by their normal
(headlight plus a fixed key light), so only geometry is shown, not texture.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
import trimesh
from PIL import Image, ImageDraw, ImageFont


def rotation(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rasterize(verts_cam, faces, K, W, H):
    """Return per-pixel depth and face index (-1 = background)."""
    z = verts_cam[:, 2]
    tri_z = z[faces]
    keep = (tri_z > 0.05).all(1)
    f = faces[keep]
    fid_all = np.nonzero(keep)[0]
    uv = (verts_cam @ K.T)[:, :2] / z[:, None]
    p = uv[f]  # (n, 3, 2)
    lo = np.floor(p.min(1)).astype(int)
    hi = np.ceil(p.max(1)).astype(int)
    inside_img = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
    p, lo, hi, f, fid_all = p[inside_img], lo[inside_img], hi[inside_img], f[inside_img], fid_all[inside_img]
    size = (hi - lo).max(1) + 1
    zbuf = np.full(H * W, np.inf)
    fbuf = np.full(H * W, -1, np.int64)
    zt = z[f]
    for lo_s, hi_s in [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10**6)]:
        sel = (size > lo_s) & (size <= hi_s)
        if not sel.any():
            continue
        span = min(hi_s, max(W, H))
        P, L, Z, F = p[sel], lo[sel], zt[sel], fid_all[sel]
        a, b, c = P[:, 0], P[:, 1], P[:, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(den) > 1e-12
        P, L, Z, F, a, b, c, den = P[ok], L[ok], Z[ok], F[ok], a[ok], b[ok], c[ok], den[ok]
        chunk = max(1, int(2e7 // (span * span)))
        for s in range(0, len(P), chunk):
            sl = slice(s, s + chunk)
            gx, gy = np.meshgrid(np.arange(span), np.arange(span))
            x = L[sl, 0, None] + gx.ravel()[None] + 0.5
            y = L[sl, 1, None] + gy.ravel()[None] + 0.5
            w0 = ((b[sl, 1, None] - c[sl, 1, None]) * (x - c[sl, 0, None]) + (c[sl, 0, None] - b[sl, 0, None]) * (y - c[sl, 1, None])) / den[sl, None]
            w1 = ((c[sl, 1, None] - a[sl, 1, None]) * (x - c[sl, 0, None]) + (a[sl, 0, None] - c[sl, 0, None]) * (y - c[sl, 1, None])) / den[sl, None]
            w2 = 1 - w0 - w1
            m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
            ti, pi = np.nonzero(m)
            if len(ti) == 0:
                continue
            # perspective-correct depth: interpolate 1/z
            inv = w0[ti, pi] / Z[sl][ti, 0] + w1[ti, pi] / Z[sl][ti, 1] + w2[ti, pi] / Z[sl][ti, 2]
            depth = 1 / inv
            idx = y[ti, pi].astype(int) * W + x[ti, pi].astype(int)
            order = np.lexsort((depth, idx))
            idx, depth, fsel = idx[order], depth[order], F[sl][ti[order]]
            first = np.ones(len(idx), bool)
            first[1:] = idx[1:] != idx[:-1]
            idx, depth, fsel = idx[first], depth[first], fsel[first]
            better = depth < zbuf[idx]
            zbuf[idx[better]] = depth[better]
            fbuf[idx[better]] = fsel[better]
    return zbuf.reshape(H, W), fbuf.reshape(H, W)


def shade(mesh, R, fbuf, base_rgb):
    n_cam = mesh.face_normals @ R.T  # normals in camera frame
    n = n_cam[np.clip(fbuf, 0, None)]
    n = n * np.where(n[..., 2:3] > 0, -1, 1)  # face the camera (camera looks along +z)
    head = np.clip(-n[..., 2], 0, 1)
    key = np.clip(n @ (-np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])), 0, 1)
    light = 0.18 + 0.55 * head + 0.35 * key
    img = np.clip(light[..., None] * np.array(base_rgb)[None, None] / 255.0, 0, 1)
    img[fbuf < 0] = 1.0
    return (img * 255).astype(np.uint8)


def main(a):
    rec = pycolmap.Reconstruction(a.model)
    image = next(i for i in rec.images.values() if i.name == a.frame)
    cam = rec.cameras[image.camera_id]
    fx, fy, cx, cy = cam.params[:4]
    s = a.scale
    W, H = int(cam.width * s), int(cam.height * s)
    K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
    T = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
    Rw = np.array(T.rotation.matrix())
    tw = np.array(T.translation)

    corners = np.concatenate([np.array(v) for v in json.loads(Path(a.scale_json).read_text())["marker_corners_m"].values()])
    pivot = corners.mean(0)
    C = -Rw.T @ tw
    for axis_cam, deg in (([0, -1, 0], a.orbit_deg), ([1, 0, 0], a.tilt_deg)):
        if deg:
            # Orbit about the board center: around the camera's up axis, then its right axis.
            Ro = rotation(Rw.T @ np.array(axis_cam, float), deg)
            C = pivot + Ro @ (C - pivot)
            Rw = Rw @ Ro.T
    C = C - a.dolly * (Rw.T @ np.array([0, 0, 1.0]))  # move back along the view axis
    tw = -Rw @ C

    tiles = []
    try:  # a TrueType font with Ø and ×; Pillow's built-in font lacks them
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", int(a.label_px * s))
    except OSError:
        font = ImageFont.load_default(size=int(a.label_px * s))

    def label_tile(tile, label):
        d = ImageDraw.Draw(tile)
        d.rectangle([0, 0, int(d.textlength(label, font=font) + 24 * s), int(a.label_px * 1.5 * s)], fill=(255, 255, 255))
        d.text((int(12 * s), int(6 * s)), label, fill=(21, 25, 31), font=font)
        return tile

    if a.photo:
        label, path = a.photo.split("=", 1)
        tiles.append(label_tile(Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS), label))
    for spec in a.mesh:
        label, path = spec.split("=", 1)
        mesh = trimesh.load(path, process=False)
        if a.crop_radius:
            # Keep faces with a vertex within crop_radius of the board center (drops the room behind).
            near = np.linalg.norm(mesh.vertices - pivot, axis=1) <= a.crop_radius
            mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[near[mesh.faces].any(1)], process=False)
        vc = mesh.vertices @ Rw.T + tw
        _, fbuf = rasterize(vc, mesh.faces, K, W, H)
        rgb = shade(mesh, Rw, fbuf, (205, 203, 196))
        tiles.append(label_tile(Image.fromarray(rgb), label))
        print(f"{label}: {len(mesh.faces)} faces, {np.mean(fbuf >= 0):.1%} of pixels covered", flush=True)

    cols = a.cols or len(tiles)
    rows = int(np.ceil(len(tiles) / cols))
    gap = int(12 * s)
    out = Image.new("RGB", (cols * W + (cols - 1) * gap, rows * H + (rows - 1) * gap), (255, 255, 255))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * (W + gap), (k // cols) * (H + gap)))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.save(a.output)
    print("wrote", a.output, out.size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="metric COLMAP model directory")
    p.add_argument("--scale-json", required=True, help="scale.json with marker_corners_m (orbit pivot)")
    p.add_argument("--frame", required=True, help="image name whose camera is the view")
    p.add_argument("--orbit-deg", type=float, default=0.0, help="orbit about the board center, around the camera's up axis")
    p.add_argument("--tilt-deg", type=float, default=0.0, help="then orbit around the camera's right axis")
    p.add_argument("--dolly", type=float, default=0.0, help="then move back along the view axis, meters")
    p.add_argument("--crop-radius", type=float, default=0.0, help="drop faces farther than this from the board center, meters (0 = keep all)")
    p.add_argument("--scale", type=float, default=1.0, help="render size relative to the camera")
    p.add_argument("--cols", type=int, default=0)
    p.add_argument("--photo", help="LABEL=image shown first for reference; it is the frame's own view, not the orbited one")
    p.add_argument("--label-px", type=float, default=26)
    p.add_argument("--mesh", action="append", required=True, help="LABEL=path.ply, repeatable")
    p.add_argument("--output", required=True)
    main(p.parse_args())
