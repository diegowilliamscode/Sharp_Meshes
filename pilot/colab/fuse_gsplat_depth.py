"""Fuse depths rendered from a trained stock gsplat 3DGS model into a metric TSDF mesh.

Mirrors 2DGS render.py's bounded TSDF settings (Open3D ScalableTSDFVolume, RGB8,
depth_scale 1, same voxel/sdf/depth truncation, keep the 50 largest clusters) so
the two backends' meshes are directly comparable.

gsplat's simple_trainer trains in a normalized world (similarity transform with
scale s). Depth is rendered with the normalized cameras the model was trained on
("RGB+ED", expected depth), divided by s to get meters, and integrated with the
metric COLMAP extrinsics.

Two checks, kept apart on purpose:
- Transform check (hard failure): opaque Gaussian centers are mapped back to meters
  with the inverse normalization and compared with the metric SfM points. A wrong
  scale or transform puts them centimeters apart; a correct one, about a millimeter.
- Depth agreement (measurement): rendered depth at projected SfM points divided by
  their metric depth. Translucent floaters in front of surfaces pull expected depth
  toward the camera, so this can be below 1 with a correct transform. It is reported,
  and only a gross mismatch (outside 0.5-2) fails.

Two meshes are written: "all" uses every Gaussian (stock); "opaque" renders only
Gaussians with opacity > --opaque_min, which drops most translucent floaters. The
opaque mesh is a diagnostic of the mesh extraction, not a different trained model.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch


def post_process_mesh(mesh, cluster_to_keep=50, min_cluster_size=50):
    """Same rule as 2DGS utils/mesh_utils.post_process_mesh."""
    mesh_0 = copy.deepcopy(mesh)
    clusters, n_triangles, _ = mesh_0.cluster_connected_triangles()
    clusters, n_triangles = np.asarray(clusters), np.asarray(n_triangles)
    if len(n_triangles) == 0:
        return mesh_0
    keep = max(1, min(int(cluster_to_keep), len(n_triangles)))
    threshold = max(np.sort(n_triangles)[-keep], min_cluster_size)
    mesh_0.remove_triangles_by_mask(n_triangles[clusters] < threshold)
    mesh_0.remove_unreferenced_vertices()
    mesh_0.remove_degenerate_triangles()
    return mesh_0


def nearest_distances(queries, points, chunk=256):
    """Distance from each query to its nearest point, chunked to bound GPU memory."""
    out = []
    for i in range(0, len(queries), chunk):
        out.append(torch.cdist(queries[i:i + chunk], points).min(1).values)
    return torch.cat(out)


@torch.no_grad()
def main(a):
    sys.path.insert(0, str(Path(a.gsplat_examples).resolve()))
    from datasets.colmap import Parser
    from gsplat.rendering import rasterization

    normalized = Parser(a.data_dir, factor=1, normalize=a.normalize, test_every=a.test_every)
    metric = Parser(a.data_dir, factor=1, normalize=False, test_every=a.test_every)
    assert normalized.image_names == metric.image_names
    scale = float(np.mean(np.linalg.norm(normalized.transform[:3, :3], axis=0)))

    splats = torch.load(a.ckpt, map_location="cuda", weights_only=True)["splats"]
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    sh_degree = int(round(np.sqrt(colors.shape[1]))) - 1
    opacities = torch.sigmoid(splats["opacities"])
    gauss = dict(means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
                 opacities=opacities, colors=colors)
    opaque_mask = opacities > a.opaque_min
    opaque = {k: v[opaque_mask] for k, v in gauss.items()}

    # Transform check: opaque centers back in meters vs. metric SfM points.
    inv = torch.tensor(np.linalg.inv(normalized.transform), dtype=torch.float32, device="cuda")
    centers_m = opaque["means"] @ inv[:3, :3].T + inv[:3, 3]
    sfm_m = torch.tensor(metric.points, dtype=torch.float32, device="cuda")
    d_mm = (nearest_distances(sfm_m, centers_m) * 1000).cpu().numpy()
    transform_check = {"sfm_points": int(len(d_mm)), "opaque_gaussians": int(opaque_mask.sum()),
                       "median_mm": float(np.median(d_mm)), "p90_mm": float(np.percentile(d_mm, 90))}
    print("transform check (SfM point -> nearest opaque Gaussian center):", transform_check, flush=True)

    indices = np.arange(len(normalized.image_names))
    if a.views == "train":
        indices = indices[indices % a.test_every != 0]

    sets = {"all": gauss, "opaque": opaque}
    volumes = {k: o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=a.voxel, sdf_trunc=a.sdf_trunc, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        for k in sets}
    ratios = {k: [] for k in sets}
    per_view = []
    for i in indices:
        name = normalized.image_names[i]
        cam = normalized.camera_ids[i]
        K = normalized.Ks_dict[cam]
        W, H = normalized.imsize_dict[cam]
        c2w = torch.tensor(normalized.camtoworlds[i], dtype=torch.float32, device="cuda")
        w2c = np.linalg.inv(metric.camtoworlds[i])
        pts = metric.points[metric.point_indices.get(name, np.zeros(0, np.int32))]
        cam_pts = pts @ w2c[:3, :3].T + w2c[:3, 3]
        uv = cam_pts @ K.T
        u, v = (uv[:, 0] / uv[:, 2]).round().astype(int), (uv[:, 1] / uv[:, 2]).round().astype(int)
        ok = (cam_pts[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        row = {"image": name, "points": int(ok.sum())}
        for key, g in sets.items():
            out, alpha, _ = rasterization(**g, viewmats=torch.linalg.inv(c2w)[None],
                                          Ks=torch.tensor(K, dtype=torch.float32, device="cuda")[None],
                                          width=W, height=H, sh_degree=sh_degree, near_plane=a.near_plane,
                                          far_plane=1e10, render_mode="RGB+ED")
            rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy()
            depth = (out[0, ..., 3] / scale).cpu().numpy().astype(np.float32)
            view_ratio = depth[v[ok], u[ok]] / cam_pts[ok, 2]
            ratios[key].append(view_ratio)
            row[f"median_depth_ratio_{key}"] = float(np.median(view_ratio)) if ok.any() else None
            row[f"mean_alpha_{key}"] = float(alpha.mean())
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray((rgb * 255).astype(np.uint8))),
                o3d.geometry.Image(np.ascontiguousarray(depth)),
                depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False, depth_scale=1.0)
            volumes[key].integrate(rgbd, intrinsic=intrinsic, extrinsic=w2c)
        per_view.append(row)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = {}
    for key, volume in volumes.items():
        stem = "fuse" if key == "all" else "fuse_opaque"
        mesh = volume.extract_triangle_mesh()
        o3d.io.write_triangle_mesh(str(out_dir / f"{stem}.ply"), mesh)
        post = post_process_mesh(mesh, a.num_cluster)
        o3d.io.write_triangle_mesh(str(out_dir / f"{stem}_post.ply"), post)
        r = np.concatenate(ratios[key])
        meshes[key] = {"files": [f"{stem}.ply", f"{stem}_post.ply"], "vertices_raw": len(mesh.vertices),
                       "vertices_post": len(post.vertices), "median_depth_ratio": float(np.median(r)),
                       "fraction_ratio_within_2pct": float(np.mean(np.abs(r - 1) < 0.02))}
    report = {
        "checkpoint": str(a.ckpt), "num_gaussians": int(gauss["means"].shape[0]), "sh_degree": sh_degree,
        "normalize_world_space": a.normalize, "world_scale_s": scale, "views": a.views,
        "fused_views": len(indices), "test_every": a.test_every,
        "depth": "gsplat RGB+ED expected depth / s, meters", "voxel_m": a.voxel, "sdf_trunc_m": a.sdf_trunc,
        "depth_trunc_m": a.depth_trunc, "num_cluster": a.num_cluster, "opaque_min": a.opaque_min,
        "transform_check": transform_check, "meshes": meshes, "per_view": per_view,
    }
    (out_dir / "fusion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_view"}, indent=2))
    if transform_check["median_mm"] > a.max_center_mm:
        raise SystemExit(f"Transform check failed: median SfM-to-Gaussian distance {transform_check['median_mm']:.2f} mm")
    if not 0.5 <= meshes["all"]["median_depth_ratio"] <= 2.0:
        raise SystemExit(f"Depth units check failed: median ratio {meshes['all']['median_depth_ratio']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gsplat_examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test_every", type=int, default=8)
    p.add_argument("--views", choices=["train", "all"], default="train")
    p.add_argument("--normalize", type=int, default=1, help="must match training normalize_world_space")
    p.add_argument("--near_plane", type=float, default=0.01, help="normalized units, as in training")
    p.add_argument("--voxel", type=float, default=0.002)
    p.add_argument("--sdf_trunc", type=float, default=0.01)
    p.add_argument("--depth_trunc", type=float, default=1.0)
    p.add_argument("--num_cluster", type=int, default=50)
    p.add_argument("--opaque_min", type=float, default=0.5)
    p.add_argument("--max_center_mm", type=float, default=3.0,
                   help="fail if the median SfM point is farther than this from an opaque Gaussian center")
    a = p.parse_args()
    a.normalize = bool(a.normalize)
    main(a)
