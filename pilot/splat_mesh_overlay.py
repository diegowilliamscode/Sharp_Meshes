"""Turntable GIF: 3DGS splats rendered with collision meshes overlaid in the same metric frame.

Splats: a tile-based EWA splatting renderer in torch (MPS), SH up to degree 3, front-to-back
alpha compositing (same model as 3DGS, not gsplat's exact kernels). Meshes: the z-buffer
rasterizer from pilot/render_meshes.py. Everything shares one COLMAP camera, orbited about the
scale board's centre.

Example (scene 2, 8 ms; the splat PLY and meshes come from the cluster run's recon/original/):
  KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python pilot/splat_mesh_overlay.py out.gif --start frame_000290.png \
    --model pilot/results/score_objects_tests/group2/metric/T08/sparse/0 \
    --scale-json pilot/results/score_objects_tests/group2/metric/T08/scale.json \
    --splat gs3d/model/ply/point_cloud_29999.ply --openmvs openmvs/scene_dense_mesh.ply \
    --gs3d gs3d/mesh/fuse_post.ply --top 0.11
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_meshes import rasterize, rotation
from load_splat import load_metric_splats

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def eval_sh(sh, d):
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    r = C0 * sh[:, 0]
    if sh.shape[1] > 1:
        r = r - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
    if sh.shape[1] > 4:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        r = (r + C2[0] * xy * sh[:, 4] + C2[1] * yz * sh[:, 5] + C2[2] * (2 * zz - xx - yy) * sh[:, 6]
             + C2[3] * xz * sh[:, 7] + C2[4] * (xx - yy) * sh[:, 8])
        if sh.shape[1] > 9:
            r = (r + C3[0] * y * (3 * xx - yy) * sh[:, 9] + C3[1] * xy * z * sh[:, 10]
                 + C3[2] * y * (4 * zz - xx - yy) * sh[:, 11] + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                 + C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + C3[5] * z * (xx - yy) * sh[:, 14]
                 + C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return (r + 0.5).clamp(0, 1)


class Splats:
    def __init__(self, g, keep):
        t = lambda a: torch.tensor(np.asarray(a)[keep], dtype=torch.float32, device=DEV)
        self.xyz, self.op, self.sh = t(g["xyz"]), t(g["opacity"]), t(g["sh"])
        S = t(g["scales"])
        R = t(g["R"])
        self.cov = R @ torch.diag_embed(S * S) @ R.transpose(1, 2)
        self.Rn = torch.tensor(g["Rn"], dtype=torch.float32, device=DEV)

    @torch.no_grad()
    def render(self, Rw, tw, K, W, H, bg, tile=16, cap=40000, zmax=None):
        """zmax: optional (H, W) per-pixel depth limit; Gaussians at or beyond it are not accumulated, so an opaque
        layer at that depth can be composited behind the result (premultiplied when bg = 0)."""
        R = torch.tensor(Rw, dtype=torch.float32, device=DEV)
        t = torch.tensor(tw, dtype=torch.float32, device=DEV)
        cam = self.xyz @ R.T + t
        z = cam[:, 2]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        ok = z > 0.03
        cam, z, idx = cam[ok], z[ok], torch.nonzero(ok)[:, 0]
        u = fx * cam[:, 0] / z + cx
        v = fy * cam[:, 1] / z + cy
        J = torch.zeros(len(z), 2, 3, device=DEV)
        J[:, 0, 0] = fx / z; J[:, 0, 2] = -fx * cam[:, 0] / z**2
        J[:, 1, 1] = fy / z; J[:, 1, 2] = -fy * cam[:, 1] / z**2
        cc = R[None] @ self.cov[idx] @ R.T[None]
        c2 = J @ cc @ J.transpose(1, 2)
        a, b, c = c2[:, 0, 0] + 0.3, c2[:, 0, 1], c2[:, 1, 1] + 0.3
        det = a * c - b * b
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt((mid * mid - det).clamp(min=0.1))
        rad = torch.ceil(3 * torch.sqrt(lam)).clamp(max=256)
        vis = (det > 0) & (u + rad >= 0) & (u - rad < W) & (v + rad >= 0) & (v - rad < H)
        u, v, z, idx, a, b, c, det, rad = u[vis], v[vis], z[vis], idx[vis], a[vis], b[vis], c[vis], det[vis], rad[vis]
        conic = torch.stack([c / det, -b / det, a / det], 1)
        campos = -R.T @ t
        dirs = self.xyz[idx] - campos
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        if getattr(self, "dir_rot", None) is not None:  # Gaussians moved rigidly by R: view them in their original frame
            dirs = torch.einsum("nji,nj->ni", self.dir_rot[idx], dirs)
        rgb = eval_sh(self.sh[idx], dirs @ self.Rn.T)
        op = self.op[idx]
        TX, TY = math.ceil(W / tile), math.ceil(H / tile)
        x0 = ((u - rad) / tile).floor().clamp(0, TX - 1).long(); x1 = ((u + rad) / tile).floor().clamp(0, TX - 1).long()
        y0 = ((v - rad) / tile).floor().clamp(0, TY - 1).long(); y1 = ((v + rad) / tile).floor().clamp(0, TY - 1).long()
        nx, ny = x1 - x0 + 1, y1 - y0 + 1
        cnt = nx * ny
        gid = torch.repeat_interleave(torch.arange(len(u), device=DEV), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        k = torch.arange(len(gid), device=DEV) - start[gid]
        tx = x0[gid] + k % nx[gid]
        ty = y0[gid] + k // nx[gid]
        tid = ty * TX + tx
        rank = torch.empty_like(z, dtype=torch.long)
        rank[torch.argsort(z)] = torch.arange(len(z), device=DEV)
        key = tid * len(z) + rank[gid]
        if DEV.type == "mps":  # exact int64 sort on the CPU (MPS sort loses precision)
            key = key.cpu()
        order = torch.argsort(key).to(DEV)
        gid, tid = gid[order], tid[order]
        ntile = TX * TY
        counts = torch.bincount(tid, minlength=ntile)
        offs = torch.cumsum(counts, 0) - counts
        img = torch.zeros(ntile, tile * tile, 3, device=DEV)
        dep = torch.zeros(ntile, tile * tile, device=DEV)
        dmed = torch.zeros(ntile, tile * tile, device=DEV)
        acc = torch.zeros(ntile, tile * tile, device=DEV)
        py, px = torch.meshgrid(torch.arange(tile, device=DEV), torch.arange(tile, device=DEV), indexing="ij")
        px, py = px.reshape(-1).float() + 0.5, py.reshape(-1).float() + 0.5
        counts_c = counts.clamp(max=cap)
        zmax_t = None
        if zmax is not None:
            zp = torch.full((TY * tile, TX * tile), float("inf"), device=DEV)
            zp[:H, :W] = torch.as_tensor(np.asarray(zmax, np.float32), device=DEV)
            zmax_t = zp.reshape(TY, tile, TX, tile).permute(0, 2, 1, 3).reshape(ntile, tile * tile)
        self.dbg = counts.reshape(TY, TX).cpu().numpy()
        tiles_sorted = torch.argsort(counts_c, descending=True)
        budget = 6_000_000
        i = 0
        while i < ntile:
            L = int(counts_c[tiles_sorted[i]].item())
            if L == 0:
                break
            B = max(1, min(ntile - i, budget // (L * tile * tile)))
            tb = tiles_sorted[i:i + B]
            j = torch.arange(L, device=DEV)
            valid = j[None] < counts_c[tb][:, None]
            pos = (offs[tb][:, None] + j[None]).clamp(max=len(gid) - 1)
            g = torch.where(valid, gid[pos], torch.zeros_like(pos))
            ox = (tb % TX).float() * tile; oy = (tb // TX).float() * tile
            dx = (ox[:, None, None] + px[None, None]) - u[g][:, :, None]
            dy = (oy[:, None, None] + py[None, None]) - v[g][:, :, None]
            cn = conic[g]
            power = -0.5 * (cn[:, :, 0:1] * dx * dx + cn[:, :, 2:3] * dy * dy) - cn[:, :, 1:2] * dx * dy
            alpha = (op[g][:, :, None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
            if zmax_t is not None:
                alpha = torch.where(z[g][:, :, None] < zmax_t[tb][:, None, :], alpha, torch.zeros_like(alpha))
            alpha = torch.where((alpha >= 1 / 255) & valid[:, :, None], alpha, torch.zeros_like(alpha))
            T = torch.cumprod(1 - alpha, 1)
            Tex = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], 1)
            w = alpha * Tex
            img[tb] = torch.einsum("blp,blc->bpc", w, rgb[g])
            dep[tb] = torch.einsum("blp,bl->bp", w, z[g])
            dmed[tb] = torch.einsum("blp,bl->bp", ((Tex >= 0.5) & (T < 0.5)).float(), z[g])  # depth at 50% opacity
            acc[tb] = w.sum(1)
            i += B
        bgt = torch.tensor(bg, dtype=torch.float32, device=DEV)
        img = img + (1 - acc)[..., None] * bgt
        dep = dep / acc.clamp(min=1e-6)
        dmed = torch.where(dmed > 0, dmed, torch.full_like(dmed, 1e9))  # never reaches 50%: nothing occludes
        def untile(x):
            x = x.reshape(TY, TX, tile, tile, -1).permute(0, 2, 1, 3, 4).reshape(TY * tile, TX * tile, -1)
            return x[:H, :W]
        self.median_depth = untile(dmed[..., None])[..., 0].cpu().numpy()
        return untile(img).cpu().numpy(), untile(dep[..., None])[..., 0].cpu().numpy(), untile(acc[..., None])[..., 0].cpu().numpy()


def mesh_shade(mesh, Rw, fbuf):
    n = (mesh.face_normals @ Rw.T)[np.clip(fbuf, 0, None)]
    n = n * np.where(n[..., 2:3] > 0, -1, 1)
    head = np.clip(-n[..., 2], 0, 1)
    kl = -np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
    return 0.25 + 0.5 * head + 0.3 * np.clip(n @ kl, 0, 1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--start", default="frame_000500.png", help="COLMAP image the orbit starts from")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--scale-json", type=Path, required=True)
    ap.add_argument("--splat", required=True, help="gsplat point_cloud_*.ply")
    ap.add_argument("--openmvs", type=Path, required=True)
    ap.add_argument("--gs3d", type=Path, required=True)
    ap.add_argument("--top", type=float, default=0.09, help="mesh crop: highest point above the board (m)")
    ap.add_argument("--crop", type=float, default=0.26, help="splat crop radius about the board centre (m)")
    ap.add_argument("--margin", type=float, default=0.03, help="mesh crop: margin around the markers' footprint (m)")
    args = ap.parse_args()
    out, nframes = args.out, args.frames
    g, rec = load_metric_splats(args.splat, str(args.model))
    corners = np.concatenate([np.array(v) for v in json.loads(args.scale_json.read_text())["marker_corners_m"].values()])
    pivot = corners.mean(0)
    crop = args.crop
    keep = np.linalg.norm(g["xyz"] - pivot, axis=1) <= crop
    _, _, vt = np.linalg.svd(corners - pivot)
    nrm = vt[2]
    nrm = nrm if np.mean((g["xyz"][keep] - pivot) @ nrm) > 0 else -nrm  # objects sit on the +normal side
    basis = np.stack([vt[0], np.cross(nrm, vt[0]), nrm])
    qc = (corners - pivot) @ basis.T
    lo, hi = qc[:, :2].min(0) - args.margin, qc[:, :2].max(0) + args.margin
    sp = Splats(g, keep)
    print("splats kept", int(keep.sum()), flush=True)

    meshes = []
    for label, path in [("OpenMVS mesh", args.openmvs), ("3DGS-TSDF mesh", args.gs3d)]:
        m = trimesh.load(path, process=False)
        # Keep the board and the objects on it: inside the markers' footprint (+margin), -1 cm to +top from the plane.
        q = (m.vertices - pivot) @ basis.T
        near = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & (q[:, 2] >= -0.01) & (q[:, 2] <= args.top)
        m = trimesh.Trimesh(m.vertices, m.faces[near[m.faces].all(1)], process=False)
        meshes.append((label, m))
        print(label, len(m.faces), "faces", flush=True)

    image = next(i for i in rec.images.values() if i.name.endswith(args.start))
    cam = rec.cameras[image.camera_id]
    fx, fy, cx, cy = cam.params[:4]
    s = 800 / cam.width
    W, H = 800, int(round(cam.height * s))
    K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
    T = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
    R0, t0 = np.array(T.rotation.matrix()), np.array(T.translation)
    C0_ = -R0.T @ t0
    bg = (0.969, 0.961, 0.941)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    frames = []
    tint = np.array([0.18, 0.44, 0.69])  # deck blue
    for k in range(nframes):
        ph = 2 * math.pi * k / nframes
        deg = 26 * math.sin(ph)
        Ro = rotation(R0.T @ np.array([0, -1.0, 0]), deg)
        C = pivot + Ro @ (C0_ - pivot)
        Rw = R0 @ Ro.T
        C = C - 0.04 * (Rw.T @ np.array([0, 0, 1.0]))
        tw = -Rw @ C
        t1 = time.time()
        rgb, sdep, acc = sp.render(Rw, tw, K, W, H, bg)
        a_mesh = 0.62 * (0.5 - 0.5 * math.cos(2 * ph))  # mesh fades in and out twice per sweep
        panels = []
        for label, m in meshes:
            zb, fb = rasterize(m.vertices @ Rw.T + tw, m.faces, K, W, H)
            light = mesh_shade(m, Rw, fb)
            hit = fb >= 0
            col = np.clip(light[..., None] * tint[None, None] * 1.6, 0, 1)
            a = np.where(hit, a_mesh, 0.0)[..., None]
            im = rgb * (1 - a) + col * a
            pil = Image.fromarray((im * 255).astype(np.uint8))
            d = ImageDraw.Draw(pil)
            txt = f"Gaussian splats + {label}"
            d.rectangle([0, 0, d.textlength(txt, font=font) + 24, 38], fill=(20, 33, 61))
            d.text((12, 7), txt, fill=(247, 245, 240), font=font)
            # mesh-opacity meter
            d.rounded_rectangle([W - 340, H - 46, W - 6, H - 6], radius=8, fill=(247, 245, 240))
            d.rectangle([W - 190, H - 34, W - 14, H - 14], outline=(20, 33, 61), width=2)
            d.rectangle([W - 188, H - 32, W - 188 + int(172 * a_mesh / 0.62), H - 16], fill=(47, 111, 176))
            d.text((W - 190 - 136, H - 37), "mesh opacity", fill=(20, 33, 61), font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20))
            panels.append(pil)
        canvas = Image.new("RGB", (2 * W + 16, H), (247, 245, 240))
        canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (W + 16, 0))
        frames.append(canvas)
        print(f"frame {k}: {time.time()-t1:.1f}s", flush=True)
        if k == 0:
            canvas.save(out.with_suffix(".first.png"))
            # also the pure splat render for a sanity check
            Image.fromarray((rgb * 255).astype(np.uint8)).save(out.with_suffix(".splat0.png"))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=255) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=90, loop=0, optimize=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
