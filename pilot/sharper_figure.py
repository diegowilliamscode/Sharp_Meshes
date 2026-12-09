"""Crops for the "sharper pictures are not sharper meshes" slide: one held-out view, every restorer.

For one COLMAP frame of a pass, writes the same crop of
  photo_<chain>.png  the frame itself, original and each restored variant
  mesh_<chain>.png   that chain's OpenMVS mesh, gray-shaded, from the frame's camera
  splat.png          the original-frame 3DGS rendered from that camera
  mesh_gs3d.png      the original-frame 3DGS-TSDF mesh from that camera
Run it on a GPU pod (the splat render uses torch).

  python pilot/sharper_figure.py <pass dir> out/ --frame frame_000560.png --box 520,240,1320,690
<pass dir> is a cluster pass folder: decoded/full/, variants/<chain>/full/, recon/<chain>/openmvs/,
recon/original/gs3d/, metric/sparse/0 and metric/scale.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_meshes import rasterize, shade
from splat_mesh_overlay import Splats
from load_splat import load_metric_splats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pass_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frame", default="frame_000560.png")
    ap.add_argument("--box", default="520,240,1320,690", help="crop x0,y0,x1,y1 in frame pixels")
    ap.add_argument("--chains", default="original,rltv,gopro,sidd,bm3d")
    ap.add_argument("--crop-radius", type=float, default=0.25, help="drop mesh faces / splats farther than this from the board centre (m)")
    a = ap.parse_args()
    P, out = a.pass_dir, a.out
    out.mkdir(parents=True, exist_ok=True)
    box = tuple(int(v) for v in a.box.split(","))
    chains = a.chains.split(",")

    for c in chains:
        src = P / "decoded/full" / a.frame if c == "original" else P / "variants" / c / "full" / a.frame
        Image.open(src).convert("RGB").crop(box).save(out / f"photo_{c}.png")
    FW, FH = Image.open(P / "decoded/full" / a.frame).size

    g, rec = load_metric_splats(str(P / "recon/original/gs3d/model/ply/point_cloud_29999.ply"), str(P / "metric/sparse/0"))
    image = next(i for i in rec.images.values() if i.name.endswith(a.frame))
    cam = rec.cameras[image.camera_id]
    fx, fy, cx, cy = cam.params[:4]
    s = FW / cam.width  # render at the decoded frame's size so the crop box lines up
    W, H = FW, int(round(cam.height * s))
    assert H == FH, (W, H, FW, FH)
    K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
    T = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
    Rw, tw = np.array(T.rotation.matrix()), np.array(T.translation)
    corners = np.concatenate([np.array(v) for v in json.loads((P / "metric/scale.json").read_text())["marker_corners_m"].values()])
    pivot = corners.mean(0)

    meshes = [(f"mesh_{c}", P / "recon" / c / "openmvs/scene_dense_mesh.ply") for c in chains]
    meshes.append(("mesh_gs3d", P / "recon/original/gs3d/mesh/fuse_post.ply"))
    for name, path in meshes:
        m = trimesh.load(path, process=False)
        near = np.linalg.norm(m.vertices - pivot, axis=1) <= a.crop_radius
        m = trimesh.Trimesh(m.vertices, m.faces[near[m.faces].any(1)], process=False)
        _, fbuf = rasterize(m.vertices @ Rw.T + tw, m.faces, K, W, H)
        Image.fromarray(shade(m, Rw, fbuf, (205, 203, 196))).crop(box).save(out / f"{name}.png")
        print(name, len(m.faces), "faces", flush=True)

    keep = np.linalg.norm(g["xyz"] - pivot, axis=1) <= 0.6  # keep the room behind the board in the render
    t0 = time.time()
    rgb, _, _ = Splats(g, keep).render(Rw, tw, K, W, H, (0.969, 0.961, 0.941))
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).crop(box).save(out / "splat.png")
    print(f"splat render {time.time() - t0:.1f} s; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
