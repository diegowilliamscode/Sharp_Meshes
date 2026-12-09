"""Load a gsplat PLY (trained in gsplat's normalized world) and map it back to the metric COLMAP frame.

Recomputes the same similarity transform gsplat's Parser(normalize=True) applies, then checks it:
SfM points should sit about a millimetre from the nearest opaque Gaussian centre.
"""
import sys
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsplat_normalize import similarity_from_cameras, align_principal_axes, transform_cameras, transform_points


def read_ply(path):
    with open(path, "rb") as f:
        names = []
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                names.append(line.split()[-1])
            elif line == "end_header":
                break
        data = np.frombuffer(f.read(n * 4 * len(names)), dtype="<f4").reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}


def quat_to_mat(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def gsplat_transform(model_dir):
    rec = pycolmap.Reconstruction(model_dir)
    c2w = []
    for im in rec.images.values():
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4)
        w2c[:3, :3] = np.array(T.rotation.matrix())
        w2c[:3, 3] = np.array(T.translation)
        c2w.append(np.linalg.inv(w2c))
    c2w = np.stack(c2w)
    pts = np.array([p.xyz for p in rec.points3D.values()])
    T1 = similarity_from_cameras(c2w)
    c2w = transform_cameras(T1, c2w)
    p = transform_points(T1, pts)
    T2 = align_principal_axes(p)
    p = transform_points(T2, p)
    T = T2 @ T1
    if np.median(p[:, 2]) > np.mean(p[:, 2]):
        T3 = np.diag([1.0, -1.0, -1.0, 1.0])
        T = T3 @ T
    return T, pts, rec


def load_metric_splats(ply, model_dir):
    d = read_ply(ply)
    T, sfm, rec = gsplat_transform(model_dir)
    # Eigenvector signs in align_principal_axes differ between numpy builds; pick the proper
    # axis flip that puts the SfM points on the Gaussians (the training run logged 1.05 mm).
    xyz_raw = np.stack([d["x"], d["y"], d["z"]], 1)
    tree = cKDTree(xyz_raw[1 / (1 + np.exp(-d["opacity"])) > 0.5])
    pn = sfm @ T[:3, :3].T + T[:3, 3]
    best = min((np.median(tree.query(pn @ np.diag(f).T)[0]), f) for f in [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)])
    T = np.diag(list(best[1]) + [1.0]) @ T
    Ti = np.linalg.inv(T)
    s = float(np.mean(np.linalg.norm(T[:3, :3], axis=0)))
    Rn = T[:3, :3] / s  # normalized-from-metric rotation
    xyz_n = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    xyz = xyz_n @ Ti[:3, :3].T + Ti[:3, 3]
    scales = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1)) / s
    Rg = quat_to_mat(np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1))
    Rg = Rn.T[None] @ Rg  # Gaussian axes in the metric frame
    opacity = 1 / (1 + np.exp(-d["opacity"]))
    dc = np.stack([d[f"f_dc_{i}"] for i in range(3)], 1)
    nrest = sum(k.startswith("f_rest_") for k in d) // 3
    rest = np.stack([d[f"f_rest_{i}"] for i in range(3 * nrest)], 1).reshape(-1, 3, nrest).transpose(0, 2, 1)
    sh = np.concatenate([dc[:, None], rest], 1)  # (N, K, 3)
    # SH directions are in the training (normalized) frame: store Rn to rotate view dirs later.
    g = dict(xyz=xyz, scales=scales, R=Rg, opacity=opacity, sh=sh, Rn=Rn)
    opaque = opacity > 0.5
    dist, _ = cKDTree(xyz[opaque]).query(sfm)
    print(f"{len(xyz)} Gaussians, scale s={s:.3f}; SfM point -> nearest opaque centre: median {np.median(dist)*1000:.2f} mm, p90 {np.percentile(dist,90)*1000:.2f} mm")
    return g, rec


if __name__ == "__main__":
    # usage: load_splat.py <point_cloud_29999.ply> <metric COLMAP sparse model the splats were trained on>
    load_metric_splats(sys.argv[1], sys.argv[2])
