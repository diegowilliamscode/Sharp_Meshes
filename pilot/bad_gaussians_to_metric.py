"""Map a trained BAD-Gaussians (nerfstudio splatfacto) model into the metric COLMAP frame.

nerfstudio's colmap dataparser re-orients, re-centres and re-scales the metric COLMAP poses, and
`ns-export gaussian-splat` writes the Gaussians in that internal frame. Rather than re-deriving
nerfstudio's convention changes, the similarity ns = s * R @ metric + t is fitted (Umeyama) between
the dataparser's camera centres and the metric COLMAP camera centres, matched by file name, and
checked against the camera orientations (OpenGL c2w in nerfstudio = R @ OpenCV c2w @ diag(1,-1,-1)).

Output: a gsplat-style checkpoint {"splats": {means, quats, scales, opacities, sh0, shN}} in meters,
so pilot/colab/fuse_gsplat_depth.py can fuse it with --normalize 0. Only the SH DC term is kept:
view-dependent terms would need rotating by R and only tint the fused mesh colours.

Runs in the BAD-Gaussians env (nerfstudio 1.0.3).
Usage: python bad_gaussians_to_metric.py <config.yml> <splat.ply> <metric sparse/0> <out_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "short": "i2", "ushort": "u2"}


def read_ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode().splitlines()
    assert "format binary_little_endian 1.0" in header, header[:3]
    n = next(int(l.split()[2]) for l in header if l.startswith("element vertex"))
    fields = [(l.split()[2], "<" + PLY_TYPES[l.split()[1]]) for l in header if l.startswith("property")]
    return np.frombuffer(raw, dtype=np.dtype(fields), count=n, offset=end)


def umeyama(src, dst):
    """dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    e = np.eye(3)
    e[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ e @ vt
    s = np.trace(np.diag(d) @ e) / xs.var(0).sum()
    return s, r, mu_d - s * r @ mu_s


def quat_mul(a, b):
    """Hamilton product, wxyz."""
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)


def mat_to_quat(m):
    w = np.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])


def main(config_yml, ply, sparse, out_dir):
    from nerfstudio.data.utils.colmap_parsing_utils import qvec2rotmat, read_images_binary

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.load(Path(config_yml).read_text(), Loader=yaml.Loader)
    dp_config = config.pipeline.datamanager.dataparser
    dp_config.data = Path(config.data)
    outputs = dp_config.setup().get_dataparser_outputs(split="train")
    ns_c2w = outputs.cameras.camera_to_worlds.numpy().astype(np.float64)
    names = [Path(f).name for f in outputs.image_filenames]

    metric = {}
    for im in read_images_binary(str(Path(sparse) / "images.bin")).values():
        r = qvec2rotmat(im.qvec)
        metric[Path(im.name).name] = (r.T, -r.T @ im.tvec)  # OpenCV c2w rotation, centre
    keep = [i for i, n in enumerate(names) if n in metric]
    assert len(keep) >= 10, f"only {len(keep)} images matched between nerfstudio and COLMAP"
    m_c = np.stack([metric[names[i]][1] for i in keep])
    n_c = ns_c2w[keep, :3, 3]
    s, r, t = umeyama(m_c, n_c)
    centre_res = np.linalg.norm(s * m_c @ r.T + t - n_c, axis=1) / s * 1000  # mm
    flip = np.diag([1.0, -1.0, -1.0])
    ang = []
    for i in keep:
        pred = r @ metric[names[i]][0] @ flip
        cos = (np.trace(pred.T @ ns_c2w[i, :3, :3]) - 1) / 2
        ang.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    ang = np.array(ang)
    check = {"matched_images": len(keep), "scale_ns_per_m": float(s),
             "centre_residual_mm": {"median": float(np.median(centre_res)), "max": float(centre_res.max())},
             "rotation_residual_deg": {"median": float(np.median(ang)), "max": float(ang.max())}}
    print(json.dumps(check))
    if centre_res.max() > 0.5 or ang.max() > 0.1:
        sys.exit(f"nerfstudio -> metric similarity does not fit the cameras: {check}")

    v = read_ply(ply)
    means_ns = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    means = (means_ns - t) @ r / s  # r^T (x - t) / s, row vectors
    log_scales = np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64) - np.log(s)
    q = np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    quats = quat_mul(np.broadcast_to(mat_to_quat(r.T), q.shape), q)
    sh0 = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1)[:, None, :]
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    splats = {"means": f32(means), "quats": f32(quats), "scales": f32(log_scales),
              "opacities": f32(v["opacity"]), "sh0": f32(sh0), "shN": torch.zeros(len(v), 0, 3)}
    torch.save({"step": -1, "splats": splats}, out_dir / "ckpt_metric.pt")
    check.update({"num_gaussians": int(len(v)), "ply": str(ply), "config": str(config_yml),
                  "ns_from_metric": {"s": float(s), "R": r.tolist(), "t": t.tolist()}})
    (out_dir / "to_metric.json").write_text(json.dumps(check, indent=2) + "\n")
    print(f"wrote {out_dir / 'ckpt_metric.pt'}: {len(v)} Gaussians")


if __name__ == "__main__":
    main(*sys.argv[1:5])
