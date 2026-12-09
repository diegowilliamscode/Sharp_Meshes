"""Mean edge width (px) of frames before and after restoration: a no-reference blur measure.

Marziliano et al. (2002) style: on the luminance, take strong gradient maxima along x (and, on the
transposed image, along y); at each, walk both ways while the profile keeps rising or falling;
the edge width is the distance between the two extrema. A sharp edge is 2-3 px wide; a motion
streak adds roughly its length along the gradient direction.

  python pilot/edge_width.py <pass dir> --variants original,rltv,gopro,sidd,bm3d --step 3 --out ew.json
<pass dir> has decoded/full/frame_*.png and variants/<name>/full/frame_*.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

R = 40  # longest half-profile followed, px


def widths_x(Y, frac=0.02):
    gx = np.zeros_like(Y)
    gx[:, 1:-1] = (Y[:, 2:] - Y[:, :-2]) / 2
    a = np.abs(gx)
    thr = np.quantile(a, 1 - frac)
    nm = (a >= thr) & (a >= np.roll(a, 1, 1)) & (a >= np.roll(a, -1, 1))
    nm[:, : R + 1] = nm[:, -R - 1 :] = False
    r, c = np.nonzero(nm)
    if len(r) > 20000:
        k = np.random.default_rng(0).choice(len(r), 20000, replace=False)
        r, c = r[k], c[k]
    s = np.sign(gx[r, c])[:, None]
    prof = Y[r[:, None], c[:, None] + np.arange(-R, R + 1)[None]] * s  # rising across the edge
    d = np.diff(prof, axis=1)  # d[:, R-1] is the step into the centre, d[:, R] the step out
    right = d[:, R:] > 0
    left = d[:, : R][:, ::-1] > 0
    wr = np.where(right.all(1), R, np.argmin(right, 1))
    wl = np.where(left.all(1), R, np.argmin(left, 1))
    return wl + wr


def frame_width(path):
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    Y = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    w = np.concatenate([widths_x(Y), widths_x(np.ascontiguousarray(Y.T))])
    return float(np.mean(w))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pass_dir", type=Path)
    ap.add_argument("--variants", default="original,rltv,gopro,sidd,bm3d")
    ap.add_argument("--step", type=int, default=3, help="use every n-th frame")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names = sorted(p.name for p in (a.pass_dir / "decoded/full").glob("frame_*.png"))[:: a.step]
    res = {}
    for v in a.variants.split(","):
        d = a.pass_dir / ("decoded/full" if v == "original" else f"variants/{v}/full")
        ws = [frame_width(d / n) for n in names if (d / n).exists()]
        res[v] = {"frames": len(ws), "mean_px": float(np.mean(ws)), "median_px": float(np.median(ws))}
        print(v, res[v], flush=True)
    a.out.write_text(json.dumps({"pass_dir": str(a.pass_dir), "step": a.step, "frames": names, "edge_width": res}, indent=1))


if __name__ == "__main__":
    main()
