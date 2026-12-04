"""Make a masked copy of a COLMAP workspace that keeps only the board and the objects on it.

Each training camera renders a reference mesh (here the OpenMVS mesh, in the same metric frame);
a pixel is kept when the first surface it sees lies within --radius of the scale board's center.
The mask is closed and dilated a little so small mesh holes and object edges are not cut.
Output images are RGBA: RGB is set to black outside the mask and alpha holds the mask, which
2DGS uses to drop background depth when it fuses the mesh. This is the DTU protocol (object
masks from reference geometry), so the masked runs are not independent of the reference mesh.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap
import trimesh
from PIL import Image
from scipy import ndimage

from render_meshes import rasterize


def main(a):
    rec = pycolmap.Reconstruction(str(a.workspace / "sparse" / "0"))
    mesh = trimesh.load(a.mesh, process=False)
    corners = np.concatenate([np.array(v) for v in json.loads(a.scale_json.read_text())["marker_corners_m"].values()])
    pivot = corners.mean(0)
    near_face = np.linalg.norm(mesh.triangles_center - pivot, axis=1) <= a.radius

    out_img = a.output / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    shutil.copytree(a.workspace / "sparse", a.output / "sparse", dirs_exist_ok=True)
    disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    kept, previews = [], []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R, t = np.array(T.rotation.matrix()), np.array(T.translation)
        _, fbuf = rasterize(mesh.vertices @ R.T + t, mesh.faces, K, cam.width, cam.height)
        m = (fbuf >= 0) & near_face[np.clip(fbuf, 0, None)]
        m = ndimage.binary_closing(m, disk(a.close_px), border_value=0)
        m = ndimage.binary_fill_holes(m)
        m = ndimage.binary_dilation(m, disk(a.dilate_px))
        rgb = np.asarray(Image.open(a.workspace / "images" / im.name).convert("RGB")).copy()
        rgb[~m] = 0
        Image.fromarray(np.dstack([rgb, (m * 255).astype(np.uint8)]), "RGBA").save(out_img / im.name)
        kept.append(float(m.mean()))
        if len(previews) < 8 and len(kept) % max(1, len(rec.images) // 8) == 1:
            previews.append(rgb[::3, ::3])
        print(f"{im.name}: kept {m.mean():.1%}", flush=True)
    Image.fromarray(np.concatenate([np.concatenate(previews[:4], 1), np.concatenate(previews[4:8], 1)], 0)).save(a.output / "mask_preview.png")
    (a.output / "mask_info.json").write_text(json.dumps({
        "reference_mesh": str(a.mesh), "radius_m": a.radius, "close_px": a.close_px, "dilate_px": a.dilate_px,
        "images": len(kept), "kept_fraction_mean": float(np.mean(kept)), "kept_fraction_min": float(np.min(kept))}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workspace", type=Path, help="COLMAP workspace with images/ and sparse/0 (PINHOLE)")
    p.add_argument("mesh", type=Path, help="reference mesh in the same metric frame")
    p.add_argument("scale_json", type=Path, help="scale.json with marker_corners_m (region center)")
    p.add_argument("output", type=Path)
    p.add_argument("--radius", type=float, default=0.25, help="keep surfaces within this distance of the board center, meters")
    p.add_argument("--close-px", type=int, default=6)
    p.add_argument("--dilate-px", type=int, default=4)
    main(p.parse_args())
