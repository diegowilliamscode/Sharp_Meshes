"""Mean blur of a pass before and after restoration, measured in the frames themselves.

  python pilot/edge_blur.py <pass dir> <out.json> [--step 3] [--points 3000]

For every --step-th frame, strong edges are found once on the original frame (Canny on a lightly smoothed copy; the
top 30% by gradient magnitude, 3000 at most, at least 26 px from the border). At each edge point the intensity profile
is sampled along the gradient direction (+-24 px, 0.5 px steps, bilinear) in the original and in every restored
variant, at the same points, so every variant is measured on the same edges. Blur = the 10-90% rise distance of that
profile between its minimum before and maximum after the edge. Profiles with contrast under 0.08 are skipped.
Reported per variant: mean and median over all kept profiles, and the number kept.

The gyro-predicted blur of the original (RL-TV's restoration.json: mean of the 16 tile kernel lengths, per frame) is
reported too, for comparison; it is the motion only, while the edge width also contains optics and processing.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

VARIANTS = ["original", "rltv", "gopro", "sidd", "bm3d"]
HALF, STEP_T = 24.0, 0.5


def gray(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit(f"cannot read {p}")
    return im.astype(np.float32) / 255.0


def edge_points(g, n, rng):
    s = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    e = cv2.Canny((s * 255).astype(np.uint8), 40, 120) > 0
    m = 26
    e[:m], e[-m:], e[:, :m], e[:, -m:] = False, False, False, False
    ys, xs = np.nonzero(e)
    keep = mag[ys, xs] >= np.quantile(mag[ys, xs], 0.7)
    ys, xs = ys[keep], xs[keep]
    if len(ys) > n:
        k = rng.choice(len(ys), n, replace=False)
        ys, xs = ys[k], xs[k]
    d = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return ys.astype(np.float32), xs.astype(np.float32), d


def widths(g, ys, xs, d):
    t = np.arange(-HALF, HALF + 1e-6, STEP_T, dtype=np.float32)
    py = ys[:, None] + d[:, 1:2] * t[None]
    px = xs[:, None] + d[:, 0:1] * t[None]
    p = map_coordinates(g, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(py.shape)
    c = len(t) // 2
    idx = np.arange(len(t))[None]
    amin = np.argmin(np.where(idx <= c, p, np.inf), axis=1)[:, None]
    amax = np.argmax(np.where(idx >= c, p, -np.inf), axis=1)[:, None]
    lo = np.take_along_axis(p, amin, 1)
    hi = np.take_along_axis(p, amax, 1)
    ok = (hi - lo)[:, 0] >= 0.08
    l10, l90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
    inside = (idx >= amin) & (idx <= amax)
    i10 = np.max(np.where(inside & (p <= l10), idx, -1), axis=1)  # last sample at or below 10%
    i90 = np.min(np.where(inside & (p >= l90), idx, 10 ** 6), axis=1)  # first sample at or above 90%
    ok &= (i10 >= 0) & (i90 < len(t)) & (i90 > i10)
    i10c, i90c = np.clip(i10, 0, len(t) - 2), np.clip(i90, 1, len(t) - 1)
    r = np.arange(len(p))

    def cross(i, j, lv):  # linear crossing of level lv between samples i and j
        a, b = p[r, i], p[r, j]
        f = np.clip((lv[:, 0] - a) / np.where(np.abs(b - a) < 1e-6, 1e-6, b - a), 0, 1)
        return t[i] + f * (t[j] - t[i])

    w = cross(i90c - 1, i90c, l90) - cross(i10c, i10c + 1, l10)
    return w[ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pass_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--points", type=int, default=3000)
    a = ap.parse_args()
    dirs = {"original": a.pass_dir / "decoded/full"}
    dirs.update({v: a.pass_dir / "variants" / v / "full" for v in VARIANTS[1:]})
    names = sorted(p.name for p in dirs["original"].glob("frame_*.png"))[:: a.step]
    rng = np.random.default_rng(0)
    acc = {v: [] for v in VARIANTS}
    for k, n in enumerate(names):
        g0 = gray(dirs["original"] / n)
        ys, xs, d = edge_points(g0, a.points, rng)
        for v in VARIANTS:
            acc[v].append(widths(g0 if v == "original" else gray(dirs[v] / n), ys, xs, d))
        if k % 10 == 0:
            print(f"{k + 1}/{len(names)} {n}: " + ", ".join(f"{v} {np.mean(acc[v][-1]):.2f}" for v in VARIANTS),
                  flush=True)
    out = {"pass_dir": str(a.pass_dir), "frames": names, "method": __doc__.strip().splitlines()[2:9], "edge_width_px": {}}
    for v in VARIANTS:
        w = np.concatenate(acc[v])
        out["edge_width_px"][v] = {"mean": float(w.mean()), "median": float(np.median(w)), "n": int(w.size)}
    rl = a.pass_dir / "variants/rltv/restoration.json"
    if rl.exists():
        fr = json.loads(rl.read_text())["frames"]
        per = [float(np.mean(f["tile_length_px"])) for f in fr if "tile_length_px" in f]
        cen = [f["kernel_centre_length_px"] for f in fr if "kernel_centre_length_px" in f]
        out["gyro_blur_px"] = {"mean_of_tile_mean": float(np.mean(per)), "median_centre": float(np.median(cen)),
                               "mean_centre": float(np.mean(cen)), "frames": len(per)}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("edge_width_px", "gyro_blur_px") if k in out}, indent=1))


if __name__ == "__main__":
    main()
