"""Per-ISO Poisson-Gaussian noise calibration from dark and flat-field video clips.

Usage:
  python pilot/calibrate_noise.py OUT --dark LABEL=SESSION --flat LABEL=SESSION [--flat LABEL=SESSION ...]
  python pilot/calibrate_noise.py OUT --synthetic-test        # known-truth check, see synthetic_test()

Each SESSION is a Sensor Recorder folder with wide.mp4 and wide_info.csv. LABEL groups the clips of
one shutter/ISO condition (one dark clip, one or more flat clips). Achieved exposure and ISO come from
wide_info.csv: the run refuses if the used frames of a clip disagree, or if the clips of one label
disagree. OUT must not exist; results are written to a temporary sibling and renamed at the end.

Method, per clip: decode with OpenCV (the same decoder the restorers use), drop the first and last
--trim-sec (handling), keep >= --min-frames frames, map 8-bit sRGB -> linear [0, 1] with the inverse
sRGB curve, and accumulate per-pixel temporal mean and unbiased variance. Pixels whose 8-bit value
hit 0 or 255 in any used frame are excluded.
  Dark clip: per-channel black level (mean of the temporal-mean map), temporal noise variance,
    fixed-pattern summary (pixel, row and column spread of the mean map, hot pixels).
  Flat clips: pixels pooled across clips, binned by temporal mean (equal-count bins on the fit half
    of a 64-px block checkerboard), bins whose mean is within 3 noise std of the clip limits dropped.
    var = alpha * mu + sigma2 fitted per channel by iteratively reweighted least squares (weight
    = pixels * (frames - 1) / (2 var^2)), with the dark point included unless the dark clip is
    clipped at code 0 (its weight capped at that of a median bin). R^2 and residuals on the fit half,
    RMSE against binned variance of the held-out half.
  Residual noise power spectrum: temporal residuals divided by the fitted std (i.e. in the
    GAT-stabilized domain, white unit noise -> flat PSD of 1), Hann-windowed 64x64 tiles fully inside
    the unclipped area, averaged over tiles and frames. Saved as PNG and .npz with summary numbers
    (spectral flatness, low/high-frequency power ratio, lag-1 spatial and temporal correlation,
    cross-channel correlation).

mu is the raw linear mean (black level included), which is what restore_bm3d.py's GAT expects by
default; sigma2_black_subtracted = sigma2 + alpha * black_level is recorded for a black-subtracted
model. CAVEAT: phone video is already demosaiced, tone-mapped, denoised and HEVC-compressed, so the
decoded pixels are not raw sensor counts and the inverse sRGB curve only approximately linearizes
them; the Poisson-Gaussian fit is an empirical description of the noise that survives the pipeline.
Synthetic check (pilot/results/noise_calib_tests/): white Poisson-Gaussian noise is recovered within 1%
without a codec or through lossless mp4, but HEVC at the phone's bits per pixel removes ~86-99% of the
variance, leaves low-frequency, channel- and frame-correlated noise (use the saved PSD, not white
sigma), and per-frame error vs the clean scene is ~2-3x the temporal variance measured here.

Import: from calibrate_noise import lookup; key, condition, exact = lookup(calibration, iso, ms).
"""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAIN = "linear_inverse_srgb_0_1"
CAVEAT = ("Phone video is already demosaiced, tone-mapped, denoised and HEVC-compressed before decoding; "
          "the inverse sRGB curve only approximately linearizes it, so var = alpha*mu + sigma2 is an empirical "
          "fit to the noise that survives that pipeline, not a raw-sensor Poisson-Gaussian calibration.")
CHANNELS = "rgb"
BLOCK = 64          # checkerboard block for fit / held-out split
TILE = 64           # noise-spectrum tile
SHADE_SIGMA = 32.0  # px, Gaussian scale of the smooth shading removed for the per-frame (spatial) estimate
N_BINS = 60
MIN_BIN_PIXELS = 500
CLIP_SIGMAS = 3.0
DARK_CLIP_LIMIT = 0.005   # fraction of dark samples at code 0 above which the dark point is not fitted
EXP_TOL, ISO_TOL = 0.005, 0.01      # within-clip relative spread
LABEL_TOL = 0.02                    # between clips of one label


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


LUT = srgb_to_linear(np.arange(256) / 255.0)          # float64 code -> linear
LIN_LO, LIN_HI = LUT[0] + 0.5 * (LUT[1] - LUT[0]), LUT[254] + 0.5 * (LUT[255] - LUT[254])


def condition_key(iso, exposure_ms):
    return f"iso{int(round(iso))}_exp{exposure_ms:.1f}"


def lookup(calibration, iso, exposure_ms):
    """Nearest condition in log2 ISO + log2 exposure. Returns (key, condition, exact).

    exact is True when the summed log2 distance is < 0.05 (same rule as restore_bm3d.py); otherwise
    the caller is extrapolating from a different ISO/shutter and should say so.
    """
    def distance(c):
        return abs(np.log2(c["iso"] / iso)) + abs(np.log2(c["exposure_ms"] / exposure_ms))
    conditions = calibration["conditions"]
    if not conditions:
        raise ValueError("Calibration has no conditions")
    key = min(conditions, key=lambda k: distance(conditions[k]))
    return key, conditions[key], bool(distance(conditions[key]) < 0.05)


# ---------------------------------------------------------------- inputs

def read_info(path):
    """wide_info.csv columns as arrays (same parsing as check_recording.read_csv)."""
    with path.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    if not rows:
        raise ValueError(f"{path} has no rows")
    out = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        try:
            out[name] = np.array([float(v) for v in values])
        except ValueError:
            out[name] = np.array(values)
    return out


def video_meta(video):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    meta = {"frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    capture.release()
    return meta


class Clip:
    """Frames [start, start + n) of a session's wide.mp4, decoded fresh on each iteration (8 GB RAM)."""

    def __init__(self, session, trim_sec, min_frames, max_frames, window="center", frames=None):
        self.session = Path(session)
        self.video = self.session / "wide.mp4"
        info_path = self.session / "wide_info.csv"
        if not self.video.exists() or not info_path.exists():
            raise ValueError(f"{self.session} needs wide.mp4 and wide_info.csv")
        meta = video_meta(self.video)
        info = read_info(info_path)
        for column in ("exposure_sec", "iso"):
            if column not in info:
                raise ValueError(f"{info_path} has no {column} column")
        self.warnings = []
        rows = len(info["iso"])
        total = meta["frames"]
        if rows != total:
            self.warnings.append(f"{self.video.name} reports {total} frames but wide_info.csv has {rows} rows; using the first {min(rows, total)}")
            total = min(rows, total)
        fps = meta["fps"] if meta["fps"] > 0 else 30.0
        trim = int(round(trim_sec * fps))
        n = total - 2 * trim
        self.window = {"mode": window}
        if frames is not None:   # explicit inclusive 0-based decoded-frame range: no trimming or window search
            first, last = frames
            if not 0 <= first <= last < total:
                raise ValueError(f"{self.session}: frame range {first}:{last} outside 0:{total - 1}")
            trim, n = first, last - first + 1
            self.window = {"mode": "range", "first": first, "last": last}
        elif max_frames and n > max_frames:
            if window == "stable":
                trim = self._stable_start(trim, n, max_frames)
            else:
                trim += (n - max_frames) // 2
            n = max_frames
        if n < min_frames:
            raise ValueError(f"{self.session}: only {n} frames after trimming {trim_sec}s from each end (need {min_frames})")
        self.start, self.n, self.fps, self.size = trim, n, fps, (meta["width"], meta["height"])
        used = slice(trim, trim + n)
        exp_ms, iso = info["exposure_sec"][used] * 1000.0, info["iso"][used]
        for name, values, tol in (("exposure", exp_ms, EXP_TOL), ("ISO", iso, ISO_TOL)):
            spread = (values.max() - values.min()) / np.median(values)
            if spread > tol:
                raise ValueError(f"{self.session}: {name} varies across used frames "
                                 f"({values.min():.4g}..{values.max():.4g}); record with fixed shutter and ISO")
        for name, values in (("exposure", info["exposure_sec"][:total] * 1000.0), ("ISO", info["iso"][:total])):
            if (values.max() - values.min()) / np.median(values) > ISO_TOL:
                self.warnings.append(f"{name} varies in the trimmed handling frames ({values.min():.4g}..{values.max():.4g})")
        self.exposure_ms, self.iso = float(np.mean(exp_ms)), float(np.mean(iso))

    def _stable_start(self, first, available, length, step=2):
        """Start of the steadiest `length`-frame window: least mean |frame / window mean - 1| on a 60x34 green thumbnail."""
        capture = cv2.VideoCapture(str(self.video))
        small = []
        try:
            for _ in range(first):
                capture.grab()
            for _ in range(available):
                ok, frame = capture.read()
                if not ok:
                    break
                small.append(cv2.resize(LUT[frame[..., 1]], (60, 34), interpolation=cv2.INTER_AREA))
        finally:
            capture.release()
        small = np.array(small)
        lo, hi = LUT[5], LUT[245]   # clipped (crushed or saturated) pixels look perfectly stable, so ignore them

        def score(s0):
            w = small[s0:s0 + length]
            m = w.mean(axis=0)
            ok = (w.min(axis=0) > lo) & (w.max(axis=0) < hi)
            dev = float(np.abs(w[:, ok] / m[ok] - 1).mean()) if ok.any() else np.inf
            return dev, float(ok.mean())

        center = (len(small) - length) // 2
        scores = {s0: score(s0) for s0 in range(0, len(small) - length + 1, step)}
        coverage = max(c for _, c in scores.values())
        if coverage < 0.05:   # e.g. a dark clip crushed to code 0: nothing to judge, keep the centre
            self.window.update(note="no unclipped thumbnail pixels; centred window kept")
            return first + center
        best = min((d, s0) for s0, (d, c) in scores.items() if c >= 0.8 * coverage)
        g = small.mean(axis=(1, 2))
        self.window.update(instability=best[0], unclipped_fraction=scores[best[1]][1],
                           centre_instability=score(center)[0], centre_unclipped_fraction=score(center)[1],
                           note=("instability = mean |frame/window mean - 1| over unclipped pixels of a 60x34 green thumbnail "
                                 "(noise included); windows must cover >= 80% of the best unclipped area"),
                           whole_clip_frame_mean_range=[float(g.min() / g.mean()), float(g.max() / g.mean())])
        return first + best[1]

    def __iter__(self):
        capture = cv2.VideoCapture(str(self.video))
        try:
            for _ in range(self.start):
                if not capture.grab():
                    raise ValueError(f"{self.video} ended while skipping")
            for _ in range(self.n):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"{self.video} ended early")
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()

    def describe(self):
        return {"session": str(self.session), "first_frame": self.start, "n_frames": self.n, "fps": self.fps,
                "size": list(self.size), "iso": self.iso, "exposure_ms": self.exposure_ms, "window": self.window,
                "warnings": self.warnings}


class ArrayClip:
    """In-memory uint8 RGB frames, for feeding synthetic frames through the same statistics code."""

    def __init__(self, frames, iso, exposure_ms, name="array"):
        self.frames, self.n, self.iso, self.exposure_ms = frames, len(frames), iso, exposure_ms
        self.session, self.warnings, self.start = name, [], 0

    def __iter__(self):
        return iter(self.frames)

    def describe(self):
        return {"session": str(self.session), "n_frames": self.n, "iso": self.iso, "exposure_ms": self.exposure_ms}


# ---------------------------------------------------------------- per-clip statistics

def clip_stats(clip, gain="none", detrend=0):
    """Per-pixel temporal mean/variance in linear light, clip mask, and drift diagnostics.

    gain: divide each frame by its global (frame) or per-row (row) brightness ratio first.
    detrend: remove a per-pixel polynomial of this order in time before the variance (slow drift that a
    gain cannot remove, e.g. tone-mapping adaptation); variance then has n - order - 1 degrees of freedom.
    """
    total = total2 = None
    clipped = None
    frame_means = []
    for frame in clip:
        lin = LUT[frame]
        hit = (frame == 0) | (frame == 255)
        if total is None:
            total, total2 = np.zeros(lin.shape), np.zeros(lin.shape)
            clipped = np.zeros(lin.shape, np.int32)
        total += lin
        total2 += lin * lin
        clipped += hit
        frame_means.append(lin.reshape(-1, 3).mean(axis=0))
    n = clip.n
    mean = total / n
    var = np.maximum(total2 - n * mean * mean, 0.0) / (n - 1)
    valid = clipped == 0
    frame_means = np.array(frame_means)
    drift = (frame_means.std(axis=0) / np.maximum(frame_means.mean(axis=0), 1e-12)).tolist()
    stats = {"mean": mean, "var": var, "valid": valid, "n": n, "frame_mean_rel_std": drift,
             "clipped_sample_fraction": [float(np.mean(clipped[..., c]) / n) for c in range(3)],
             "zero_sample_fraction": None, "gain_correction": gain}
    stats["detrend_order"] = detrend
    if gain != "none" or detrend:
        if n - detrend - 1 < 10:
            raise ValueError(f"{clip.session}: {n} frames too few for detrend order {detrend}")
        basis = np.linalg.qr(np.vander(np.linspace(-1, 1, n), detrend + 1, increasing=True))[0]   # orthonormal columns
        coeff = [np.zeros_like(total) for _ in range(detrend + 1)]
        total[:] = 0
        total2[:] = 0
        if gain != "none":
            weight = np.where(valid, mean, 0.0)
            axis = (0, 1) if gain == "frame" else (1,)
            denom = np.maximum(weight.sum(axis=axis, keepdims=True), 1e-12)
        for t, frame in enumerate(clip):
            lin = LUT[frame]
            if gain != "none":
                g = np.where(denom > 1e-9, (lin * valid).sum(axis=axis, keepdims=True) / denom, 1.0)
                lin = lin / np.maximum(g, 1e-6)
            total += lin
            total2 += lin * lin
            for k in range(detrend + 1):
                coeff[k] += basis[t, k] * lin
        stats["mean"] = mean = total / n
        residual = total2 - sum(c * c for c in coeff)    # sum of squares about the fitted polynomial
        stats["var"] = np.maximum(residual, 0.0) / (n - detrend - 1)
    return stats


def dark_summary(clip, stats):
    zero = np.zeros(3)
    for frame in clip:
        zero += (frame == 0).reshape(-1, 3).mean(axis=0)
    zero /= clip.n
    mean, var = stats["mean"], stats["var"]
    out = {"black_level": [], "temporal_var": [], "zero_sample_fraction": zero.tolist(),
           "fixed_pattern": {"pixel_std": [], "row_std": [], "col_std": [], "hot_pixels": []}}
    for c in range(3):
        m = mean[..., c]
        med = np.median(m)
        mad = 1.4826 * np.median(np.abs(m - med)) + 1e-12
        hot = m > med + 8 * mad + 6 * np.sqrt(np.median(var[..., c]) / stats["n"])
        keep = ~hot
        tv = float(var[..., c][keep].mean())
        fpn_var = max(float(m[keep].var()) - tv / stats["n"], 0.0)
        out["black_level"].append(float(m[keep].mean()))
        out["temporal_var"].append(tv)
        out["fixed_pattern"]["pixel_std"].append(fpn_var ** 0.5)
        out["fixed_pattern"]["row_std"].append(float(m.mean(axis=1).std()))
        out["fixed_pattern"]["col_std"].append(float(m.mean(axis=0).std()))
        out["fixed_pattern"]["hot_pixels"].append(int(hot.sum()))
        out.setdefault("spatial_var", []).append(float(stats["var_spatial"][..., c][keep].mean()))
    out["fixed_pattern"]["note"] = ("pixel_std = spatial std of the temporal-mean map minus its temporal-noise part; "
                                    "row/col_std = std of row/column means of that map (linear units)")
    return out


def shading(mean, valid, sigma=SHADE_SIGMA):
    """Smooth illumination estimate from the temporal mean over unclipped pixels.

    Gaussian-weighted local linear regression of log intensity on (x, y): exact for multiplicative
    (exponential) lighting gradients and unbiased at the frame border, unlike a plain Gaussian blur.
    """
    H, W = mean.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) / sigma
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    out = np.empty_like(mean)
    for c in range(mean.shape[2]):
        m = (valid[..., c] if valid.ndim == 3 else valid).astype(np.float64)
        L = np.log(np.maximum(mean[..., c], 1e-6))
        s0, sx, sy = blur(m), blur(m * xx), blur(m * yy)
        sxx, sxy, syy = blur(m * xx * xx), blur(m * xx * yy), blur(m * yy * yy)
        t0, tx, ty = blur(m * L), blur(m * xx * L), blur(m * yy * L)
        A = np.stack([np.stack([s0, sx, sy], -1), np.stack([sx, sxx, sxy], -1), np.stack([sy, sxy, syy], -1)], -2)
        b = np.stack([t0, tx, ty], -1)
        ok = s0 > 1e-3
        A[~ok] = np.eye(3)
        b[~ok] = 0
        beta = np.linalg.solve(A, b[..., None])[..., 0]
        fit = beta[..., 0] + beta[..., 1] * xx + beta[..., 2] * yy
        out[..., c] = np.where(ok, np.exp(fit), mean[..., c])
    return out


def add_spatial(stats, valid=None):
    """Per-frame noise variance about the smooth shading, averaged over frames.

    mean_t[(f_t - S)^2] = var * (n-1)/n + (mean - S)^2: the temporal part plus the temporally static part
    (noise frozen by inter-frame coding or temporal filtering, fixed-pattern noise, PRNU, paper texture),
    without another decode pass. S removes structure coarser than ~SHADE_SIGMA px, including that part
    of very low-frequency noise.
    """
    stats["shade"] = shading(stats["mean"], stats["valid"] if valid is None else valid)
    n = stats["n"]
    stats["var_spatial"] = stats["var"] * (n - 1) / n + (stats["mean"] - stats["shade"]) ** 2
    return stats


def checkerboard(shape):
    yy, xx = np.indices(shape[:2])
    return ((yy // BLOCK + xx // BLOCK) % 2) == 0


def bin_stats(mus, vs, ns, edges):
    """Binned mean intensity, mean variance and pixel count, per bin."""
    idx = np.clip(np.searchsorted(edges, mus, side="right") - 1, 0, len(edges) - 2)
    count = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.bincount(idx, mus, len(edges) - 1) / count
        var = np.bincount(idx, vs, len(edges) - 1) / count
        frames = np.bincount(idx, ns, len(edges) - 1) / count
    return mu, var, count, frames


def wls(x, y, w, quadratic=False):
    cols = [x, np.ones_like(x)] + ([x * x] if quadratic else [])
    A = np.column_stack(cols) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return coef


def fit_channel(flats, dark, c, fit_mask, field="var", dark_field="temporal_var"):
    """IRLS fit of var = alpha*mu + sigma2 for channel c on flats[field]; returns a result dict."""
    def gather(select):
        mus, vs, ns = [], [], []
        for s in flats:
            keep = s["valid"][..., c] & (fit_mask if select else ~fit_mask)
            mus.append(s["mean"][..., c][keep])
            vs.append(s[field][..., c][keep])
            ns.append(np.full(int(keep.sum()), s["n"], float))
        return np.concatenate(mus), np.concatenate(vs), np.concatenate(ns)

    mu_f, v_f, n_f = gather(True)
    mu_h, v_h, n_h = gather(False)
    if len(mu_f) < N_BINS * MIN_BIN_PIXELS:
        raise ValueError(f"Channel {CHANNELS[c]}: only {len(mu_f)} unclipped flat pixels; need a less saturated, brighter-varying flat")
    edges = np.unique(np.quantile(mu_f, np.linspace(0, 1, N_BINS + 1)))
    edges[-1] = np.nextafter(edges[-1], np.inf)
    bmu, bvar, bcount, bframes = bin_stats(mu_f, v_f, n_f, edges)
    hmu, hvar, hcount, _ = bin_stats(mu_h, v_h, n_h, edges)
    sd = np.sqrt(np.maximum(bvar, 0))
    inside = (bcount >= MIN_BIN_PIXELS) & (bmu - CLIP_SIGMAS * sd > LIN_LO) & (bmu + CLIP_SIGMAS * sd < LIN_HI)
    if inside.sum() < 5:
        raise ValueError(f"Channel {CHANNELS[c]}: only {inside.sum()} intensity bins are populated and more than "
                         f"{CLIP_SIGMAS:g} noise std from 0/255 (median bin std {np.nanmedian(sd):.3g} vs median mean "
                         f"{np.nanmedian(bmu):.3g}); check that the flat clips are still and not saturated")
    x, y, cnt, fr = bmu[inside], bvar[inside], bcount[inside], bframes[inside]
    use_dark = dark["zero_sample_fraction"][c] < DARK_CLIP_LIMIT
    if use_dark:
        x = np.append(x, dark["black_level"][c])
        y = np.append(y, dark[dark_field][c])
        cnt = np.append(cnt, np.median(cnt))           # dark weight capped at a median bin
        fr = np.append(fr, dark["n"])
    coef = wls(x, y, np.ones_like(x))
    for _ in range(4):
        model = np.maximum(coef[0] * x + coef[1], 1e-3 * y.max())
        w = cnt * (fr - 1) / (2 * model ** 2)
        coef = wls(x, y, w)
    unconstrained = {"alpha": float(coef[0]), "sigma2": float(coef[1])}
    if coef[1] < 0:
        # Variance at zero signal cannot be negative, and a negative sigma2 makes the GAT clamp every pixel below
        # -sigma2/alpha to zero (restore_bm3d would black them out). Refit through the origin (sigma2 = 0).
        a1 = max(float(np.sum(x * y) / np.sum(x * x)), 1e-12)
        for _ in range(4):
            w = cnt * (fr - 1) / (2 * np.maximum(a1 * x, 1e-3 * y.max()) ** 2)
            a1 = float(np.sum(w * x * y) / np.sum(w * x * x))
        coef = np.array([a1, 0.0])
    alpha, sigma2 = float(coef[0]), float(coef[1])
    pred = alpha * x + sigma2
    ybar = np.sum(w * y) / np.sum(w)
    r2 = 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - ybar) ** 2)
    quad = wls(x, y, w, quadratic=True)
    hin = inside & (hcount >= MIN_BIN_PIXELS)
    hpred = alpha * hmu[hin] + sigma2
    herr = hvar[hin] - hpred
    return {
        "alpha": alpha, "sigma2": sigma2, "r2": float(r2),
        "heldout_rmse": float(np.sqrt(np.mean(herr ** 2))),
        "heldout_rel_rmse": float(np.sqrt(np.mean((herr / hpred) ** 2))),
        "heldout_bins": int(hin.sum()),
        "fit_rel_residual_rms": float(np.sqrt(np.mean(((y - pred) / pred) ** 2))),
        "dark_point_used": bool(use_dark),
        "sigma2_constrained": bool(unconstrained["sigma2"] < 0), "unconstrained": unconstrained,
        "quadratic": {"alpha": float(quad[0]), "sigma2": float(quad[1]), "c_mu2": float(quad[2]),
                      "c_mu2_share_at_mu_0.5": float(quad[2] * 0.25 / max(quad[0] * 0.5 + quad[1] + quad[2] * 0.25, 1e-20))},
        "bins": {"mu": bmu[inside].tolist(), "var": bvar[inside].tolist(), "pixels": bcount[inside].astype(int).tolist(),
                 "rel_residual": ((bvar[inside] - (alpha * bmu[inside] + sigma2)) / (alpha * bmu[inside] + sigma2)).tolist(),
                 "heldout_mu": hmu[hin].tolist(), "heldout_var": hvar[hin].tolist()},
        "excluded_bins": int((~inside).sum()), "pixels_fit": int(len(mu_f)), "pixels_heldout": int(len(mu_h)),
    }


def _spectrum_summary(psd, cross_psd):
    fy, fx = np.meshgrid(np.fft.fftfreq(TILE), np.fft.fftfreq(TILE), indexing="ij")
    radius = np.hypot(fy, fx)
    nodc = radius > 0
    out = {"stabilized_variance": [], "spectral_flatness": [], "low_high_power_ratio": [],
           "lag1_corr_horizontal": [], "lag1_corr_vertical": []}
    for c in range(3):
        p = psd[c]
        acf = np.real(np.fft.ifft2(p))
        out["stabilized_variance"].append(float(p[nodc].mean()))
        out["spectral_flatness"].append(float(np.exp(np.mean(np.log(np.maximum(p[nodc], 1e-12)))) / p[nodc].mean()))
        out["low_high_power_ratio"].append(float(p[nodc & (radius < 0.125)].mean() / p[radius > 0.375].mean()))
        out["lag1_corr_horizontal"].append(float(acf[0, 1] / acf[0, 0]))
        out["lag1_corr_vertical"].append(float(acf[1, 0] / acf[0, 0]))
    var = np.array([cross_psd[i, i][nodc].mean() for i in range(3)])
    out["cross_channel_corr_tiles"] = [[float(cross_psd[i, j][nodc].mean() / np.sqrt(var[i] * var[j])) for j in range(3)]
                                       for i in range(3)]
    return out


def noise_spectrum(clip, stats, alpha, sigma2, spatial=None, max_frames=40):
    """Cross-spectra of stabilized residuals on fully-valid TILE x TILE tiles, plus correlation summaries.

    "temporal": residual f_t - temporal mean, divided by sqrt(alpha*mu + sigma2) of the temporal fit.
    "total" (when spatial = (alpha_s, sigma2_s) and stats has "shade"): residual f_t - smooth shading, divided by
    the spatial fit's std; this includes the temporally static noise and is what a single frame contains.
    psd_cross[i, j] = Re E[F_i conj(F_j)] / sum(window^2): white unit noise gives psd_cross[i, i] = 1.
    """
    H, W = stats["mean"].shape[:2]
    th, tw = H // TILE, W // TILE
    crop = (slice(0, th * TILE), slice(0, tw * TILE))
    mean = stats["mean"][crop]
    valid = stats["valid"][crop].all(axis=2)
    tile_ok = valid.reshape(th, TILE, tw, TILE).all(axis=(1, 3))
    if tile_ok.sum() == 0:
        return None
    kinds = {"temporal": (mean, np.sqrt(stats["n"] / (stats["n"] - 1) /
                                        np.maximum(np.array(alpha) * mean + np.array(sigma2), 1e-12)))}
    if spatial is not None:
        kinds["total"] = (stats["shade"][crop], 1 / np.sqrt(np.maximum(np.array(spatial[0]) * mean + np.array(spatial[1]), 1e-12)))
    win = np.outer(np.hanning(TILE), np.hanning(TILE))
    acc = {k: np.zeros((3, 3, TILE, TILE)) for k in kinds}
    count = 0
    step = max(1, stats["n"] // max_frames)
    lag, energy, cross, row_var = np.zeros(3), np.zeros(3), np.zeros((3, 3)), np.zeros(3)
    prev = None
    for t, frame in enumerate(clip):
        lin = LUT[frame][crop]
        z = np.where(valid[..., None], (lin - mean) * kinds["temporal"][1], 0.0)
        if prev is not None:
            lag += (z * prev).reshape(-1, 3).sum(axis=0)
        energy += (z * z).reshape(-1, 3).sum(axis=0)
        flat = z[valid]
        cross += flat.T @ flat
        nvalid = np.maximum(valid.sum(axis=1), 1)
        row_var += ((z.sum(axis=1) / nvalid[:, None]) ** 2 * nvalid[:, None])[valid.sum(axis=1) > W // 4].mean(axis=0)
        prev = z
        if t % step:
            continue
        for k, (ref, scale) in kinds.items():
            r = z if k == "temporal" else (lin - ref) * scale
            tiles = r.reshape(th, TILE, tw, TILE, 3).transpose(0, 2, 4, 1, 3)[tile_ok]   # (k, 3, T, T)
            tiles = tiles - tiles.mean(axis=(2, 3), keepdims=True)
            f = np.fft.fft2(tiles * win, axes=(2, 3))
            acc[k] += np.real(np.einsum("kiyx,kjyx->ijyx", f, np.conj(f))) / np.sum(win ** 2)
        count += int(tile_ok.sum())
    sd = np.sqrt(np.diag(cross))
    psds = {}
    for k in kinds:
        acc[k] /= count
        psds[k] = acc[k]
    summary = {"tile": TILE, "tiles_per_frame": int(tile_ok.sum()), "frames_used": int(count // max(tile_ok.sum(), 1)),
               **_spectrum_summary(np.array([psds["temporal"][i, i] for i in range(3)]), psds["temporal"]),
               "temporal_lag1_corr": (lag / energy * stats["n"] / (stats["n"] - 1)).tolist(),
               "row_mean_variance_ratio": (row_var / stats["n"] / (energy / stats["n"] / valid.sum())).tolist(),
               "cross_channel_corr": (cross / np.outer(sd, sd)).tolist(),
               "note": ("PSD of temporal residuals divided by the fitted noise std (GAT-stabilized units): white unit noise "
                        "gives PSD 1 everywhere, flatness 1, low/high ratio 1, lag-1 correlations 0. Hann-windowed, "
                        "tile-mean removed (DC bin not meaningful). row_mean_variance_ratio >> 1 means row banding or flicker. "
                        "'total' is the same for per-frame residuals about the smooth shading, stabilized by the spatial fit.")}
    if "total" in psds:
        summary["total"] = _spectrum_summary(np.array([psds["total"][i, i] for i in range(3)]), psds["total"])
    return psds, summary


# ---------------------------------------------------------------- plots

def plot_fit(path, key, fits, dark, fits_spatial=None):
    colors = ["#d62728", "#2ca02c", "#1f77b4"]
    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for c, fit in enumerate(fits):
        b = fit["bins"]
        mu = np.array(b["mu"])
        axes[0].plot(mu, b["var"], "o", ms=3, color=colors[c], label=f"{CHANNELS[c].upper()} bins (fit half)")
        axes[0].plot(b["heldout_mu"], b["heldout_var"], "x", ms=3, color=colors[c], alpha=0.5)
        xs = np.linspace(0, max(mu.max(), 1e-3) * 1.05, 100)
        axes[0].plot(xs, fit["alpha"] * xs + fit["sigma2"], "-", color=colors[c], lw=1,
                     label=f"{CHANNELS[c].upper()}: a={fit['alpha']:.3g}, s2={fit['sigma2']:.3g}, R2={fit['r2']:.4f}")
        marker = "s" if fit["dark_point_used"] else "D"
        axes[0].plot(dark["black_level"][c], dark["temporal_var"][c], marker, ms=7, mfc="none", color=colors[c])
        axes[1].plot(mu, 100 * np.array(b["rel_residual"]), "o-", ms=3, color=colors[c])
        if fits_spatial:
            fs = fits_spatial[c]
            ms = np.array(fs["bins"]["mu"])
            axes[0].plot(ms, fs["bins"]["var"], "^", ms=3, mfc="none", color=colors[c], alpha=0.7)
            axes[0].plot(xs, fs["alpha"] * xs + fs["sigma2"], "--", color=colors[c], lw=1,
                         label=f"{CHANNELS[c].upper()} per-frame: a={fs['alpha']:.3g}, s2={fs['sigma2']:.3g}, R2={fs['r2']:.3f}")
            axes[1].plot(ms, 100 * np.array(fs["bins"]["rel_residual"]), "^--", ms=3, mfc="none", color=colors[c], alpha=0.7)
    axes[0].set_ylabel("variance (linear$^2$)")
    axes[0].set_title(f"{key}: temporal variance (dots, solid) and per-frame variance about smooth shading (triangles, dashed)\n"
                      "squares: dark point fitted; diamonds: dark clipped, not fitted; x: held out", fontsize=8)
    axes[0].legend(fontsize=7)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylabel("residual %")
    axes[1].set_xlabel("temporal mean, linear (inverse sRGB) [0,1]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_psd(path, key, psds, summary):
    kinds = list(psds)
    fig, axes = plt.subplots(len(kinds), 4, figsize=(14, 3.4 * len(kinds)), squeeze=False)
    fy, fx = np.meshgrid(np.fft.fftfreq(TILE), np.fft.fftfreq(TILE), indexing="ij")
    radius = np.fft.fftshift(np.hypot(fy, fx))
    edges = np.linspace(0, 0.71, 25)
    for row, kind in enumerate(kinds):
        summ = summary if kind == "temporal" else summary[kind]
        for c in range(3):
            shifted = np.fft.fftshift(psds[kind][c, c])
            ax = axes[row, c]
            im = ax.imshow(np.log10(np.maximum(shifted, 1e-4)), extent=[-0.5, 0.5, 0.5, -0.5], cmap="magma")
            ax.set_title(f"{kind} {CHANNELS[c].upper()} log10 PSD (flat={summ['spectral_flatness'][c]:.2f})", fontsize=8)
            ax.set_xlabel("cycles/px")
            fig.colorbar(im, ax=ax, fraction=0.046)
            idx = np.digitize(radius.ravel(), edges)
            prof = [shifted.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(edges))]
            axes[row, 3].plot(0.5 * (edges[1:] + edges[:-1]), prof, color=["#d62728", "#2ca02c", "#1f77b4"][c], label=CHANNELS[c].upper())
        axes[row, 3].axhline(1, color="k", lw=0.5, ls="--")
        axes[row, 3].set_yscale("log")
        axes[row, 3].set_xlabel("radial frequency (cycles/px)")
        axes[row, 3].set_title(f"{kind} radial PSD (1 = white unit noise)", fontsize=8)
        axes[row, 3].legend(fontsize=7)
    fig.suptitle(f"{key}: residual noise power spectrum, GAT-stabilized units (temporal: vs temporal mean; "
                 "total: per-frame vs smooth shading)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_dark(path, key, stats, dark):
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9))
    for c in range(3):
        m = stats["mean"][..., c]
        lo, hi = np.percentile(m, [0.5, 99.5])
        im = axes[c].imshow(m, vmin=lo, vmax=hi if hi > lo else lo + 1e-6, cmap="gray")
        axes[c].set_title(f"{key} dark mean {CHANNELS[c].upper()}: black={dark['black_level'][c]:.4g}, "
                          f"FPN std={dark['fixed_pattern']['pixel_std'][c]:.2g}", fontsize=7)
        axes[c].axis("off")
        fig.colorbar(im, ax=axes[c], fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- driver

def calibrate_condition(key, label, dark_clip, flat_clips, out, gain, log=print, detrend=0):
    t0 = time.time()
    dark_stats = clip_stats(dark_clip, "none")
    dark_stats = add_spatial(dark_stats, valid=np.ones_like(dark_stats["valid"]))   # crushed blacks still count here
    dark = dark_summary(dark_clip, dark_stats)
    dark["n"] = dark_clip.n
    flats = [add_spatial(clip_stats(c, gain, detrend)) for c in flat_clips]
    shapes = {s["mean"].shape for s in flats} | {dark_stats["mean"].shape}
    if len(shapes) != 1:
        raise ValueError(f"{label}: clips differ in resolution {shapes}")
    fit_mask = checkerboard(flats[0]["mean"].shape)
    fits = [fit_channel(flats, dark, c, fit_mask) for c in range(3)]
    alpha, sigma2 = [f["alpha"] for f in fits], [f["sigma2"] for f in fits]
    fits_s = [fit_channel(flats, dark, c, fit_mask, "var_spatial", "spatial_var") for c in range(3)]
    alpha_s, sigma2_s = [f["alpha"] for f in fits_s], [f["sigma2"] for f in fits_s]
    warnings = [w for c in [dark_clip] + flat_clips for w in c.warnings]
    for c, f in enumerate(fits):
        if f["alpha"] <= 0:
            warnings.append(f"{CHANNELS[c]}: alpha <= 0; restore_bm3d.py will refuse this condition")
        for kind, ff in (("temporal", f), ("per-frame", fits_s[c])):
            if ff["sigma2_constrained"]:
                warnings.append(f"{CHANNELS[c]} {kind}: unconstrained sigma2 {ff['unconstrained']['sigma2']:.3g} < 0; "
                                "refitted with sigma2 = 0")
        if not f["dark_point_used"]:
            warnings.append(f"{CHANNELS[c]}: dark clip has {100 * dark['zero_sample_fraction'][c]:.1f}% samples at code 0 "
                            "(black crushed); dark point not fitted, sigma2 extrapolated from flat bins")
    drift = max(max(s["frame_mean_rel_std"]) for s in flats)
    if drift > 0.003 and gain == "none":
        warnings.append(f"flat frame-mean brightness varies by {100 * drift:.2f}% (flicker or drift); consider --gain-correction frame or row")
    # Spectrum on the brightest-coverage flat (most valid tiles) and on the dark clip.
    psds = {}
    for name, clip, stats in [("flat", flat_clips[int(np.argmax([s['valid'].all(axis=2).sum() for s in flats]))],
                               flats[int(np.argmax([s['valid'].all(axis=2).sum() for s in flats]))]),
                              ("dark", dark_clip, dark_stats)]:
        if name == "flat" and gain != "none":
            stats = dict(stats)   # residuals are taken against the uncorrected mean in that case
            stats.update(add_spatial(clip_stats(clip, "none")))
        result = noise_spectrum(clip, stats, alpha, sigma2, spatial=(alpha_s, sigma2_s))
        if result is not None:
            psds[name] = result
    files = {"fit_plot": f"fit_{key}.png", "dark_plot": f"dark_{key}.png"}
    plot_fit(out / files["fit_plot"], key, fits, dark, fits_s)
    plot_dark(out / files["dark_plot"], key, dark_stats, dark)
    nps = {}
    for name, (spectra, summary) in psds.items():
        files[f"nps_{name}_plot"] = f"nps_{name}_{key}.png"
        files[f"nps_{name}_npz"] = f"nps_{name}_{key}.npz"
        plot_psd(out / files[f"nps_{name}_plot"], f"{key} {name}", spectra, summary)
        diag = lambda m: np.array([m[i, i] for i in range(3)])
        arrays = {"psd": diag(spectra["temporal"]), "psd_cross": spectra["temporal"]}
        if "total" in spectra:
            arrays.update(psd_total=diag(spectra["total"]), psd_total_cross=spectra["total"])
        np.savez(out / files[f"nps_{name}_npz"], **arrays,
                 layout="psd: channel,fy,fx; psd_cross: channel_i,channel_j,fy,fx = Re E[F_i conj F_j]; DC at [0,0] (np.fft order)",
                 units="GAT-stabilized; white unit noise = 1. psd/psd_cross: temporal residuals stabilized by alpha/sigma2; "
                       "psd_total/psd_total_cross: per-frame residuals about smooth shading stabilized by alpha_spatial/sigma2_spatial")
        nps[name] = summary
        for kind, summ in (("temporal", summary), ("total", summary.get("total"))):
            if name == "flat" and summ and abs(np.mean(summ["stabilized_variance"]) - 1) > 0.15:
                warnings.append(f"{kind} stabilized residual variance {np.round(summ['stabilized_variance'], 3).tolist()} is far from 1")
    flat_desc = [c.describe() for c in flat_clips]
    condition = {
        "iso": round(float(np.mean([c.iso for c in [dark_clip] + flat_clips])), 3),
        "exposure_ms": round(float(np.mean([c.exposure_ms for c in [dark_clip] + flat_clips])), 4),
        "black_level": dark["black_level"], "alpha": alpha, "sigma2": sigma2,
        "fit_r2": [f["r2"] for f in fits], "heldout_rmse": [f["heldout_rmse"] for f in fits],
        "n_frames": int(min(c.n for c in [dark_clip] + flat_clips)),
        "dark_session": str(dark_clip.session), "flat_sessions": list(dict.fromkeys(str(c.session) for c in flat_clips)),
        "flat_frame_ranges": [[str(c.session), c.start, c.start + c.n - 1] for c in flat_clips],
        "label": label, "mu_reference": "raw_linear",
        "sigma2_black_subtracted": [s + a * b for s, a, b in zip(sigma2, alpha, dark["black_level"])],
        "heldout_rel_rmse": [f["heldout_rel_rmse"] for f in fits],
        "dark_temporal_var": dark["temporal_var"], "dark_point_used": [f["dark_point_used"] for f in fits],
        "dark": {k: v for k, v in dark.items() if k not in ("black_level", "temporal_var")},
        "alpha_spatial": alpha_s, "sigma2_spatial": sigma2_s,
        "fit_r2_spatial": [f["r2"] for f in fits_s], "heldout_rmse_spatial": [f["heldout_rmse"] for f in fits_s],
        "heldout_rel_rmse_spatial": [f["heldout_rel_rmse"] for f in fits_s],
        "sigma2_spatial_black_subtracted": [s + a * b for s, a, b in zip(sigma2_s, alpha_s, dark["black_level"])],
        "spatial_to_temporal_var_at_mu_0.18": [(a2 * 0.18 + s2) / (a1 * 0.18 + s1) for a1, s1, a2, s2 in zip(alpha, sigma2, alpha_s, sigma2_s)],
        "spatial_method": (f"per-frame variance about smooth shading (Gaussian-normalized convolution of the temporal mean, "
                           f"sigma {SHADE_SIGMA:g} px), averaged over frames = var*(n-1)/n + (mean - shading)^2; includes noise "
                           "frozen across frames by coding/temporal filtering, fixed-pattern noise, PRNU and any paper texture"),
        "fits": {CHANNELS[c]: f for c, f in enumerate(fits)},
        "fits_spatial": {CHANNELS[c]: f for c, f in enumerate(fits_s)},
        "flat_frame_mean_rel_std": [s["frame_mean_rel_std"] for s in flats],
        "flat_clipped_sample_fraction": [s["clipped_sample_fraction"] for s in flats],
        "gain_correction": gain, "noise_spectrum": nps, "clips": {"dark": dark_clip.describe(), "flat": flat_desc},
        "files": files, "warnings": warnings, "seconds": round(time.time() - t0, 1),
    }
    log(f"{key}: alpha={np.round(alpha, 7).tolist()} sigma2={np.array(sigma2).round(9).tolist()} "
        f"R2={np.round(condition['fit_r2'], 4).tolist()} heldout_rel={np.round(condition['heldout_rel_rmse'], 4).tolist()} "
        f"({condition['seconds']} s)")
    log(f"  per-frame: alpha={np.round(alpha_s, 7).tolist()} sigma2={np.array(sigma2_s).round(9).tolist()} "
        f"R2={np.round(condition['fit_r2_spatial'], 4).tolist()} "
        f"var ratio at mu 0.18={np.round(condition['spatial_to_temporal_var_at_mu_0.18'], 2).tolist()}")
    for w in warnings:
        log(f"  warning: {w}")
    return condition


def parse_pairs(items, flag):
    pairs = []
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"{flag} expects LABEL=SESSION_DIR, got {item!r}")
        label, path = item.split("=", 1)
        frames = None
        if "@" in path:   # SESSION@first:last, inclusive 0-based decoded-frame indices
            path, spec = path.rsplit("@", 1)
            try:
                first, last = (int(v) for v in spec.split(":"))
            except ValueError:
                raise SystemExit(f"{flag} frame range must be @first:last, got {spec!r}")
            frames = (first, last)
        pairs.append((label, Path(path), frames))
    return pairs


def run(output, dark_items, flat_items, trim_sec=0.5, min_frames=20, max_frames=0, gain="none", argv=None, log=print,
        skip_failed=False, window="center", detrend=0):
    output = Path(output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    darks, flats = {}, {}
    for label, path, *rest in dark_items:
        if label in darks:
            raise SystemExit(f"Label {label} has more than one --dark clip")
        darks[label] = Clip(path, trim_sec, min_frames, max_frames, window, rest[0] if rest else None)
    for label, path, *rest in flat_items:
        flats.setdefault(label, []).append(Clip(path, trim_sec, min_frames, max_frames, window, rest[0] if rest else None))
    if set(darks) != set(flats):
        raise SystemExit(f"Every label needs one --dark and >= 1 --flat; dark labels {sorted(darks)}, flat labels {sorted(flats)}")
    keys = {}
    for label in darks:
        clips = [darks[label]] + flats[label]
        for name, values in (("ISO", [c.iso for c in clips]), ("exposure", [c.exposure_ms for c in clips])):
            if (max(values) - min(values)) / np.median(values) > LABEL_TOL:
                raise SystemExit(f"Label {label}: clips disagree on {name}: " +
                                 ", ".join(f"{c.session.name}={v:.4g}" for c, v in zip(clips, values)))
        key = condition_key(np.mean([c.iso for c in clips]), np.mean([c.exposure_ms for c in clips]))
        if key in keys:
            raise SystemExit(f"Labels {keys[key]} and {label} are the same condition {key}")
        keys[key] = label
    tmp = output.with_name(output.name + f".partial-{os.getpid()}")
    tmp.mkdir(parents=True)
    t0 = time.time()
    try:
        conditions, failed = {}, {}
        for key, label in sorted(keys.items()):
            try:
                conditions[key] = calibrate_condition(key, label, darks[label], flats[label], tmp, gain, log, detrend)
            except ValueError as error:
                if not skip_failed:
                    raise
                failed[key] = {"label": label, "error": str(error), "dark_session": str(darks[label].session),
                               "flat_sessions": [str(c.session) for c in flats[label]]}
                log(f"{key} ({label}) FAILED, skipped: {error}")
        if not conditions:
            raise ValueError("No condition could be calibrated")
        report = {"domain": DOMAIN, "conditions": conditions, "failed_conditions": failed,
                  "mu_reference": "raw_linear", "caveat": CAVEAT,
                  "method": __doc__.split("Import:")[0].strip(),
                  "decoder": {"opencv": cv2.__version__, "color": "cv2.VideoCapture BGR -> RGB, FFmpeg default YUV->RGB matrix"},
                  "settings": {"trim_sec": trim_sec, "min_frames": min_frames, "max_frames": max_frames, "window": window,
                               "detrend_order": detrend,
                               "bins": N_BINS,
                               "checkerboard_block_px": BLOCK, "clip_sigmas": CLIP_SIGMAS,
                               "dark_clip_limit": DARK_CLIP_LIMIT, "gain_correction": gain},
                  "command": argv, "host": {"machine": platform.machine(), "system": platform.system()},
                  "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1)}
        (tmp / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
        if output.exists():
            raise SystemExit(f"{output} appeared during the run; results left in {tmp}")
        tmp.rename(output)
    except BaseException:
        log(f"failed; partial results in {tmp}")
        raise
    log(f"wrote {output / 'calibration.json'} ({report['seconds']} s)")
    return report


# ---------------------------------------------------------------- synthetic test

def linear_to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def synth_frames(n, size, truth, scene, rng):
    """Poisson-Gaussian frames in linear light, encoded with the sRGB curve to uint8 RGB."""
    H, W = size[1], size[0]
    gain = np.array([0.8, 1.0, 0.6])
    if scene == "dark":
        clean = np.zeros((H, W, 3))
    else:
        x = np.linspace(0, 1, W)[None, :, None]
        y = np.linspace(0, 1, H)[:, None, None]
        clean = (0.002 * (450 ** x)) * (0.75 + 0.5 * y) * gain * scene      # 0.0015 .. ~1.2*scene
    alpha, read2, black = truth["alpha"], truth["read_var"], truth["black"]
    for _ in range(n):
        z = black + alpha * rng.poisson(clean / alpha) + rng.normal(0, np.sqrt(read2), clean.shape)
        yield np.round(linear_to_srgb(z) * 255).astype(np.uint8)


PHONE_BPP = 6.28e6 / (1920 * 1080 * 30)   # bits per pixel of the iPhone wide.mp4 (6.28 Mb/s HEVC, 1080p30)


def write_session(path, frames, n, size, iso, exposure_ms, codec):
    path.mkdir(parents=True)
    with (path / "wide_info.csv").open("w") as f:
        f.write("# synthetic Poisson-Gaussian test clip\nframe_index,exposure_sec,iso\n")
        for i in range(n):
            f.write(f"{i},{exposure_ms / 1000:.6f},{iso}\n")
    rate = f"{PHONE_BPP * size[0] * size[1] * 30 / 1e6:.3f}M"   # same bits per pixel as the phone
    args = {"lossless": ["-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", "-pix_fmt", "rgb24"],
            "hevc_vt": ["-c:v", "hevc_videotoolbox", "-b:v", rate, "-pix_fmt", "yuv420p", "-tag:v", "hvc1"],
            "x265": ["-c:v", "libx265", "-b:v", rate, "-pix_fmt", "yuv420p", "-tag:v", "hvc1", "-x265-params", "log-level=error"]}[codec]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                             "-r", "30", "-i", "-", *args, str(path / "wide.mp4")], stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def synthetic_test(output, codecs=("direct", "lossless", "hevc_vt"), seconds=2.5, size=(1920, 1080), seed=0):
    """Render dark + two flat clips per known truth, run the calibration, compare recovered alpha/sigma2."""
    output = Path(output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    truths = {"hi_noise": {"iso": 1600, "exposure_ms": 2.0, "alpha": 2e-3, "read_var": 4e-5, "black": 0.01},
              "mid_noise": {"iso": 400, "exposure_ms": 8.0, "alpha": 5e-4, "read_var": 5e-6, "black": 0.01}}
    n = int(round(seconds * 30))
    results = {"truths": truths, "frames_per_clip": n, "size": list(size), "runs": {},
               "hevc_bitrate_mbps": PHONE_BPP * size[0] * size[1] * 30 / 1e6}
    for codec in codecs:
        t0 = time.time()
        rng = np.random.default_rng(seed)       # same noise realisations for every codec
        dark_items, flat_items, conditions = [], [], {}
        if codec == "direct":
            out = output / "calib_direct"
            out.mkdir()
        trim = int(round(0.5 * 30))
        for name, t in truths.items():
            key = condition_key(t["iso"], t["exposure_ms"])
            clips = {}
            for kind, scene in (("dark", "dark"), ("flat1", 0.5), ("flat2", 1.0)):
                frames = synth_frames(n, size, t, scene, rng)
                if codec == "direct":
                    kept = [f for i, f in enumerate(frames) if trim <= i < n - trim]
                    clips[kind] = ArrayClip(kept, t["iso"], t["exposure_ms"], f"{name}_{kind}")
                else:
                    session = output / "sessions" / codec / f"{name}_{kind}"
                    write_session(session, frames, n, size, t["iso"], t["exposure_ms"], codec)
                    (dark_items if kind == "dark" else flat_items).append((name, session))
            if codec == "direct":
                conditions[key] = calibrate_condition(key, name, clips["dark"], [clips["flat1"], clips["flat2"]], out, "none")
                del clips
        t_render = time.time() - t0
        if codec == "direct":
            report = {"domain": DOMAIN, "conditions": conditions, "mu_reference": "raw_linear"}
            (out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
        else:
            report = run(output / f"calib_{codec}", dark_items, flat_items, argv=f"synthetic {codec}")
        rows = {}
        for name, t in truths.items():
            key, cond, exact = lookup(report, t["iso"], t["exposure_ms"])
            assert exact and cond["label"] == name
            sig_true = t["read_var"] - t["alpha"] * t["black"]
            rows[name] = {"key": key,
                          "alpha": cond["alpha"], "alpha_err_pct": [100 * (a / t["alpha"] - 1) for a in cond["alpha"]],
                          "sigma2": cond["sigma2"], "sigma2_true_raw_mu": sig_true,
                          "sigma2_black_subtracted": cond["sigma2_black_subtracted"],
                          "read_var_err_pct": [100 * (s / t["read_var"] - 1) for s in cond["sigma2_black_subtracted"]],
                          "alpha_spatial": cond["alpha_spatial"], "sigma2_spatial": cond["sigma2_spatial"],
                          "alpha_spatial_err_pct": [100 * (a / t["alpha"] - 1) for a in cond["alpha_spatial"]],
                          "spatial_to_temporal_var_at_mu_0.18": cond["spatial_to_temporal_var_at_mu_0.18"],
                          "black_level": cond["black_level"], "fit_r2": cond["fit_r2"],
                          "heldout_rel_rmse": cond["heldout_rel_rmse"],
                          "nps_flat": {k: cond["noise_spectrum"].get("flat", {}).get(k) for k in
                                       ("stabilized_variance", "spectral_flatness", "low_high_power_ratio",
                                        "lag1_corr_horizontal", "temporal_lag1_corr", "cross_channel_corr")},
                          "warnings": cond["warnings"]}
            print(f"[{codec}] {name}: alpha err % {np.round(rows[name]['alpha_err_pct'], 2).tolist()}  "
                  f"read-var err % {np.round(rows[name]['read_var_err_pct'], 2).tolist()}  "
                  f"per-frame alpha err % {np.round(rows[name]['alpha_spatial_err_pct'], 1).tolist()}")
        results["runs"][codec] = {"conditions": rows, "render_encode_seconds": round(t_render, 1),
                                  "total_seconds": round(time.time() - t0, 1)}
        if codec != "direct":
            shutil.rmtree(output / "sessions" / codec)     # rendered clips are large and reproducible from the seed
    (output / "synthetic_test.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {output / 'synthetic_test.json'}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="new folder for calibration.json and plots (must not exist)")
    parser.add_argument("--dark", action="append", metavar="LABEL=SESSION", help="dark clip (lens covered) for LABEL")
    parser.add_argument("--flat", action="append", metavar="LABEL=SESSION[@first:last]",
                        help="flat-field clip for LABEL (repeatable); @first:last restricts it to that inclusive decoded-frame "
                             "range, e.g. one steady brightness level of a multi-level clip")
    parser.add_argument("--trim-sec", type=float, default=0.5, help="seconds dropped at each end of a clip (default 0.5)")
    parser.add_argument("--min-frames", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=0, help="cap on used frames per clip (0 = all)")
    parser.add_argument("--window", choices=["center", "stable"], default="center",
                        help="with --max-frames: take the centred frames, or the steadiest window (least scene/brightness change)")
    parser.add_argument("--gain-correction", choices=["none", "frame", "row"], default="none",
                        help="divide each flat frame by its global (frame) or per-row (row) brightness ratio before the "
                             "temporal statistics, to remove lamp flicker; row also removes genuine row noise")
    parser.add_argument("--detrend", type=int, default=0, metavar="ORDER",
                        help="remove a per-pixel polynomial of this order in time from flat clips before the variance "
                             "(2 = quadratic; for slow drift a gain cannot remove)")
    parser.add_argument("--skip-failed", action="store_true",
                        help="record a condition whose fit fails (e.g. saturated flat) under failed_conditions and continue")
    parser.add_argument("--synthetic-test", action="store_true", help="run the known-truth synthetic check into OUTPUT")
    parser.add_argument("--codecs", default="direct,lossless,hevc_vt", help="synthetic test: direct,lossless,hevc_vt,x265")
    parser.add_argument("--seconds", type=float, default=2.5, help="synthetic test clip length")
    parser.add_argument("--size", default="1920x1080", help="synthetic test frame size WxH")
    args = parser.parse_args(argv)
    if args.synthetic_test:
        synthetic_test(args.output, tuple(args.codecs.split(",")), args.seconds,
                       tuple(int(v) for v in args.size.lower().split("x")))
        return
    if not args.dark or not args.flat:
        parser.error("--dark and --flat are required (or use --synthetic-test)")
    run(args.output, parse_pairs(args.dark, "--dark"), parse_pairs(args.flat, "--flat"), args.trim_sec,
        args.min_frames, args.max_frames, args.gain_correction, argv=sys.argv, skip_failed=args.skip_failed, window=args.window,
        detrend=args.detrend)


if __name__ == "__main__":
    main()
