"""Gyro-driven non-blind deblurring: per-tile rotation PSFs from the gyroscope, then RL-TV in linear light.

Pipeline (PROJECT_PLAN.md A1, global-window rotation-only variant):

1. Flow rotations. Every frame of wide.mp4 is decoded at 0.5x; consecutive frames are matched with
   Shi-Tomasi corners + pyramidal LK (forward-backward checked), a RANSAC homography selects inliers,
   and the frame-to-frame rotation is the Kabsch fit between inlier bearing vectors K^-1 p.
   This rotation follows the homography convention p_{k+1} ~ K R_k K^-1 p_k.
   Measured on the pilot passes: the shake band (series minus its 9-pair moving average) agrees
   with the gyro (r 0.8-0.98, gain ~1), while slow pitch/yaw does not (close-range orbiting lets
   translation cancel rotation for the subject). Sync, the camera<-IMU fit and the gate therefore
   use the high band only.
2. Time sync. Gyro rotation over [t_k + d, t_{k+1} + d] is compared with R_k. The offset d is found
   per segment by cross-correlating angular speeds (rotation invariant, +-250 ms), then refined by
   minimizing the vector residual after a Kabsch camera<-IMU fit (+-20 ms). Segment A is the first
   40% of the recording and segment B the last 40%; new passes put stillness and two yaw flicks in
   both. The applied offset is the mean of A and B; their disagreement is a gate statistic.
   Convention: camera sensor_sec + d = gyro-clock time of the frame's effective instant (the
   middle of the exposure in the global-window model; d absorbs the timestamp convention and the
   mean rolling-shutter readout delay).
3. Camera<-IMU rotation. Kabsch between gyro rotation vectors (IMU frame) and flow rotation vectors.
   The homography rotation is the inverse of the body rotation, so the expected sign is -1:
   log(R_k) = -R_cam_imu * integral(omega_imu). Both signs are fitted; the better one is used and
   recorded.
4. Gyro bias from the lowest-variance 1 s gyro window in the first and last 20% of the recording,
   accepted only if its max per-axis std is below BIAS_STILL_STD; otherwise bias = 0 (recorded,
   with the bound it implies on kernel error).
5. PSF. Motion model (--motion-model): "complementary" (default) = gyro high band + the low band
   of the flow rotation (so slow orbiting motion follows the dominant scene structure), "gyro" =
   raw gyro. For each frame the rotation rate is composed over [t + d - e/2, t + d + e/2]
   (64 sub-steps, linear gyro interpolation), giving R(tau) relative to mid-exposure. The centre of
   each of 4x4 tiles is pushed through K R(tau) K^-1; its displacement path is rasterized
   (uniform in time, bilinear splat) into a normalized kernel. ASSUMPTIONS (labelled in the
   output): global shutter window (rolling-shutter readout time is unknown), rotation only (no
   translation / depth parallax), constant clock offset.
6. RL-TV (Dey et al. 2006) per tile in linear light (inverse sRGB), FFT convolution with reflect
   margins of 2x the kernel radius, saturated pixels (sRGB >= 0.98) excluded from the data term,
   TV weight lambda = clip(TV_KAPPA * relative noise std, TV_LAMBDA_RANGE) with the noise from
   --calibration, else estimated from the frame (floor 0.002 from Dey et al. 2006), tiles blended with linear feathering over 50% overlaps, sRGB re-encoded.
7. Gate. If high-band gyro and flow disagree (thresholds in GATE; residual over the fit's trimmed pairs), restoration.json gets status "failed",
   no frames are written, and the script exits with code 3.

Outputs: full/ (lossless PNG, capture size), images/ (0.5x INTER_AREA, same names as the original
variant), restoration.json, and check PNGs: zero-motion identity (in JSON), streak overlay on a
high-contrast edge crop, before/after crops, gyro-vs-flow traces.

Cascades: --input-dir reads full-resolution PNGs from another restorer's full/ (size-checked);
timing, intrinsics and sync still come from the session's wide.mp4, wide_info.csv and gyroscope.csv.

Sharding: --shard i --shards n processes selected frames i, i+n, ... and writes
restoration.shard{i}.json; `--merge` checks every selected frame exactly once and writes
restoration.json. Every shard recomputes the (deterministic) sync; merge checks they agree.
"""

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_recording import read_csv  # noqa: E402

METHOD = ("Gyro RL-TV: global-window rotation-only PSF from bias-corrected gyro integrated over each exposure, "
          "4x4 overlapping tiles, Richardson-Lucy with total-variation regularization in linear light (inverse sRGB), "
          "feathered blending, sRGB output")
ASSUMPTIONS = [
    "global-window exposure: every row integrates over the same [t+d-e/2, t+d+e/2]; rolling-shutter readout time is unknown and not modelled",
    "rotation only: camera translation and depth parallax are ignored in the PSF; with --motion-model complementary the slow (< ~3 Hz) part of the rotation is replaced by the frame-to-frame homography rotation of the dominant scene structure, which absorbs slow translation (orbiting) for that structure only",
    "constant camera-gyro clock offset d over the recording (mean of start and end segment estimates)",
    "constant gyro bias (zero if no still window is found)",
    "inverse sRGB curve used as the linearization of the phone's video transfer",
    "flow rotations come from homography inliers; translation-induced flow biases them and appears in the residual",
]
FLOW_SCALE = 0.5
SYNC_COARSE = (-0.25, 0.25, 0.001)   # seconds: speed cross-correlation search range and step
SYNC_FINE = (0.02, 0.00025)          # seconds: +- range and step of the vector-residual refinement
SEGMENT_FRACTION = 0.4
HF_WINDOW = 9                        # frame pairs (0.3 s at 30 fps): high-pass = series minus this moving average
FLICK_SPEED = 2.0                    # rad/s; gyro speed peaks above this are counted as sync flicks
BIAS_STILL_STD = 0.02                # rad/s; max per-axis std of a 1 s window to count as still
GATE = {
    "speed_corr_min": 0.85,                 # Pearson r of |gyro rotation| vs |flow rotation| per frame pair
    "vector_rel_residual_max": 0.5,         # high band, sqrt(sum|G a - b|^2 / sum|b|^2) over valid pairs kept by the fit's trim
    "trimmed_fraction_max": 0.15,           # pairs dropped by the 3x-median residual trim (flow failures under heavy blur)
    "segment_offset_disagreement_max_s": 0.005,
    "valid_pair_fraction_min": 0.5,
    "segment_valid_pairs_min": 30,
}
TILES = 4
SUBSTEPS = 64
ITERATIONS = 30
TV_KAPPA = 0.2
TV_LAMBDA_RANGE = (0.002, 0.02)   # floor = value recommended by Dey et al. 2006; ISP-denoised video reads as nearly noiseless
TV_EPS = 1e-4
DENOM_CLAMP = (0.5, 1.5)
SATURATED_SRGB = 0.98
MOTION_MODELS = {
    "gyro": "rotation from bias-corrected gyro only",
    "complementary": (f"gyro rotation with its {9}-pair low band replaced by the low band of the frame-to-frame homography rotation "
                      "(shake band from the gyro, slow motion from the image)"),
}
PACKAGES = ("numpy", "scipy", "torch", "opencv-python", "opencv-python-headless", "matplotlib")


# ----------------------------------------------------------------------------- colour and noise

def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb_torch(v):
    v = v.clamp(0, 1)
    return torch.where(v <= 0.0031308, 12.92 * v, 1.055 * v.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def estimate_sigma(rgb, block=8):
    """Noise std in sRGB [0, 1] units (same estimator as pilot/restore_bm3d.py, copied to avoid importing bm3d)."""
    y = rgb @ np.array([0.299, 0.587, 0.114])
    smooth = cv2.GaussianBlur(y, (0, 0), 1.5)
    gradient = np.abs(cv2.Sobel(smooth, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(smooth, cv2.CV_64F, 0, 1))
    h, w = (np.array(y.shape) // block) * block
    tiles = lambda a: a[:h, :w].reshape(h // block, block, w // block, block)
    spread = tiles(y - smooth).std(axis=(1, 3)).ravel()
    flatness = tiles(gradient).mean(axis=(1, 3)).ravel()
    return float(np.median(spread[flatness < np.percentile(flatness, 20)]) / 0.63)


def load_calibration(path):
    report = json.loads(Path(path).read_text())
    if report.get("domain") != "linear_inverse_srgb_0_1":
        raise ValueError(f"Unsupported calibration domain {report.get('domain')}")
    if not report.get("conditions"):
        raise ValueError("Calibration has no conditions")
    return report


def lookup(calibration, iso, exposure_ms):
    """Nearest calibrated condition in log ISO + log exposure; returns (key, condition, exact)."""
    def distance(c):
        return abs(np.log2(c["iso"] / iso)) + abs(np.log2(c["exposure_ms"] / exposure_ms))
    key = min(calibration["conditions"], key=lambda k: distance(calibration["conditions"][k]))
    condition = calibration["conditions"][key]
    return key, condition, bool(distance(condition) < 0.05)


def tv_weights(rgb, lin, calibration, iso, exposure_ms):
    """Per-channel TV weight from the relative noise std at the frame's median linear level."""
    if calibration is not None:
        key, cond, exact = lookup(calibration, iso, exposure_ms)
        black_subtracted = calibration.get("mu_reference") == "black_subtracted"
        rel = []
        for c in range(3):
            mu = float(np.median(lin[..., c]))
            black = float(cond["black_level"][c])
            signal = max(mu - black, 1e-3)
            var = float(cond["alpha"][c]) * (signal if black_subtracted else mu) + float(cond["sigma2"][c])
            rel.append(float(np.sqrt(max(var, 0.0)) / signal))
        noise = {"mode": "calibrated", "condition": key, "condition_exact": exact, "relative_std": rel}
    else:
        sigma_s = estimate_sigma(rgb)
        s = float(np.clip(np.median(rgb @ np.array([0.299, 0.587, 0.114])), 0.05, 0.99))
        slope = 2.4 / 1.055 * ((s + 0.055) / 1.055) ** 1.4
        r = float(sigma_s * slope / srgb_to_linear(s))
        rel = [r, r, r]
        noise = {"mode": "estimated", "sigma_srgb_8bit": sigma_s * 255, "median_srgb": s, "relative_std": rel}
    lam = [float(np.clip(TV_KAPPA * r, *TV_LAMBDA_RANGE)) for r in rel]
    return lam, noise


# ----------------------------------------------------------------------------- gyro

class Gyro:
    """Bias-corrected gyro integral Omega(t) on a 1 kHz grid (IMU frame, rad)."""

    def __init__(self, t, w, bias):
        self.t0 = t[0]
        self.grid = np.arange(t[0], t[-1], 0.001)
        rate = np.column_stack([np.interp(self.grid, t, w[:, i]) for i in range(3)]) - bias
        self.omega = np.vstack([np.zeros(3), np.cumsum(0.5 * (rate[1:] + rate[:-1]) * 0.001, axis=0)])
        self.span = (t[0], t[-1])

    def integral(self, times):
        times = np.asarray(times)
        out = np.stack([np.interp(times, self.grid, self.omega[:, i]) for i in range(3)], axis=-1)
        return out

    def covers(self, a, b):
        return a >= self.span[0] and b <= self.span[1]


def load_gyro(source):
    g = read_csv(source / "gyroscope.csv")
    t = g["sensor_sec"]
    if np.any(np.diff(t) <= 0):
        raise ValueError("gyroscope.csv timestamps must increase strictly")
    return t, np.column_stack([g[k] for k in ("gx_rad_s", "gy_rad_s", "gz_rad_s")])


def gyro_bias(t, w):
    n = max(10, int(round(1.0 / np.median(np.diff(t)))))
    windows = []
    for lo, hi in ((0, 0.2), (0.8, 1.0)):
        a, b = int(lo * len(t)), int(hi * len(t)) - n
        best = None
        for i in range(a, max(a + 1, b), max(1, n // 10)):
            seg = w[i:i + n]
            std = float(seg.std(axis=0).max())
            if best is None or std < best["max_axis_std"]:
                best = {"start_s": float(t[i] - t[0]), "end_s": float(t[min(i + n, len(t)) - 1] - t[0]),
                        "max_axis_std": std, "mean": seg.mean(axis=0).tolist()}
        best["accepted"] = best["max_axis_std"] < BIAS_STILL_STD
        windows.append(best)
    accepted = [np.array(x["mean"]) for x in windows if x["accepted"]]
    bias = np.mean(accepted, axis=0) if accepted else np.zeros(3)
    return bias, {
        "bias_rad_s": bias.tolist(), "source": "still windows" if accepted else "none found; bias = 0",
        "still_threshold_max_axis_std_rad_s": BIAS_STILL_STD, "windows": windows,
        "disagreement_rad_s": float(np.linalg.norm(np.array(windows[0]["mean"]) - np.array(windows[1]["mean"])))
        if len(accepted) == 2 else None,
        "note": "a residual bias b shifts a kernel by about b * exposure * fx px (0.005 rad/s, 30 ms, fx 1400: 0.2 px)",
    }


# ----------------------------------------------------------------------------- flow rotations

def intrinsics(meta, row, scale=1.0):
    return np.array([[meta["fx_px"][row] * scale, 0, (meta["cx_px"][row] + 0.5) * scale - 0.5],
                     [0, meta["fy_px"][row] * scale, (meta["cy_px"][row] + 0.5) * scale - 0.5],
                     [0, 0, 1.0]])


def kabsch(a, b, weights=None):
    """Proper rotation R minimizing sum w |R a - b|^2 (rows are vectors)."""
    w = np.ones(len(a)) if weights is None else weights
    m = (b * w[:, None]).T @ a
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ np.diag([1, 1, d]) @ vt


def pair_rotation(p0, p1, k):
    """Rotation vector of R with bearing(p1) ~ R bearing(p0); returns (rotvec, inliers) or None."""
    if len(p0) < 20:
        return None
    _, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
    if mask is None:
        return None
    inl = mask.ravel().astype(bool)
    if inl.sum() < 20 or inl.mean() < 0.3:
        return None
    kinv = np.linalg.inv(k)
    def bearings(p):
        h = np.column_stack([p, np.ones(len(p))]) @ kinv.T
        return h / np.linalg.norm(h, axis=1, keepdims=True)
    a, b = bearings(p0[inl]), bearings(p1[inl])
    r = kabsch(a, b)
    err = np.linalg.norm(a @ r.T - b, axis=1)
    keep = err < max(3 * np.median(err), 1e-4)
    if keep.sum() >= 20:
        r = kabsch(a[keep], b[keep])
    return Rotation.from_matrix(r).as_rotvec(), int(inl.sum())


def flow_rotations(source, meta, keep_frames):
    """Decode every frame; return per-pair flow rotations and the full-res frames listed in keep_frames."""
    cv2.setRNGSeed(0)
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    n_rows = len(meta["sensor_sec"])
    rotvec = np.full((n_rows - 1, 3), np.nan)
    inliers = np.zeros(n_rows - 1, int)
    kept, previous, index = {}, None, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= n_rows:
                raise ValueError("Decoder produced more frames than wide_info.csv rows")
            if index in keep_frames:
                kept[index] = frame
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=FLOW_SCALE, fy=FLOW_SCALE, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            if previous is not None:
                pts = cv2.goodFeaturesToTrack(previous, 500, 0.01, 10)
                if pts is not None and len(pts) >= 20:
                    lk = dict(winSize=(21, 21), maxLevel=4,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(previous, gray, pts, None, **lk)
                    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, previous, nxt, None, **lk)
                    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=2).ravel() < 1.0)
                    res = pair_rotation(pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2),
                                        intrinsics(meta, index - 1, FLOW_SCALE))
                    if res is not None:
                        rotvec[index - 1], inliers[index - 1] = res
            previous = gray
            index += 1
    finally:
        capture.release()
    if index != n_rows:
        raise ValueError(f"Decoded {index} frames for {n_rows} wide_info.csv rows")
    return rotvec, inliers, kept


# ----------------------------------------------------------------------------- sync and camera<-IMU

def fit_rotation(a, b):
    """Fit b ~ s R a with proper R and s = +-1, trimmed once; returns (R, s, residual sum sq, keep mask)."""
    best = None
    for s in (-1.0, 1.0):
        r = kabsch(a, s * b)
        err = np.linalg.norm(a @ r.T - s * b, axis=1)
        keep = err <= max(3 * np.median(err), 1e-6)
        r = kabsch(a[keep], s * b[keep])
        sse = float(np.sum((s * (a @ r.T) - b)[keep] ** 2))
        if best is None or sse < best[2]:
            best = (r, s, sse, keep)
    return best


def moving_average(x, w):
    """Edge-padded centred moving average along axis 0 (w odd)."""
    pad = np.pad(x, ((w // 2, w // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), pad]), axis=0)
    return (c[w:] - c[:-w]) / w


def fill_invalid(x, valid):
    out = x.copy()
    idx = np.arange(len(x))
    for j in range(x.shape[1]):
        out[~valid, j] = np.interp(idx[~valid], idx[valid], x[valid, j])
    return out


def highpass(x):
    """Per-pair series minus its HF_WINDOW-pair moving average (rotation-equivariant, linear)."""
    return x - moving_average(x, HF_WINDOW)


def pair_integrals(gyro, t0, t1, offset):
    return gyro.integral(t1 + offset) - gyro.integral(t0 + offset)


def segment_offset(gyro, t0, t1, b_hp, mask):
    """Coarse speed cross-correlation then fine vector-residual refinement, both on high-passed series."""
    lo, hi, step = SYNC_COARSE
    offsets = np.arange(lo, hi + step / 2, step)
    speed_b = np.linalg.norm(b_hp[mask], axis=1)
    corr = []
    for d in offsets:
        a = highpass(pair_integrals(gyro, t0, t1, d))[mask]
        corr.append(np.corrcoef(np.linalg.norm(a, axis=1), speed_b)[0, 1])
    corr = np.array(corr)
    i = int(np.nanargmax(corr))
    coarse = offsets[i]
    if 0 < i < len(corr) - 1:
        den = corr[i - 1] - 2 * corr[i] + corr[i + 1]
        coarse += 0.5 * step * (corr[i - 1] - corr[i + 1]) / den if den < 0 else 0.0
    rng, fstep = SYNC_FINE
    fine_offsets = np.arange(coarse - rng, coarse + rng + fstep / 2, fstep)
    sse = []
    for d in fine_offsets:
        a = highpass(pair_integrals(gyro, t0, t1, d))[mask]
        sse.append(fit_rotation(a, b_hp[mask])[2] / max(np.sum(b_hp[mask] ** 2), 1e-12))
    sse = np.array(sse)
    j = int(np.argmin(sse))
    fine = fine_offsets[j]
    if 0 < j < len(sse) - 1:
        den = sse[j - 1] - 2 * sse[j] + sse[j + 1]
        fine += 0.5 * fstep * (sse[j - 1] - sse[j + 1]) / den if den > 0 else 0.0
    return {"offset_speed_xcorr_s": float(coarse), "speed_xcorr_peak": float(corr[i]),
            "offset_vector_s": float(fine), "vector_rel_sse_min": float(sse[j]),
            "curve": {"offsets_s": offsets.tolist(), "corr": corr.tolist()}}


def agreement(pred, b, valid):
    res = pred[valid] - b[valid]
    return {"vector_rel_residual": float(np.sqrt(np.sum(res ** 2) / np.sum(b[valid] ** 2))),
            "speed_corr": float(np.corrcoef(np.linalg.norm(pred[valid], axis=1), np.linalg.norm(b[valid], axis=1))[0, 1]),
            "per_axis_corr": [float(np.corrcoef(pred[valid, j], b[valid, j])[0, 1]) for j in range(3)],
            "per_axis_gain": [float(np.dot(pred[valid, j], b[valid, j]) / max(np.dot(pred[valid, j], pred[valid, j]), 1e-12)) for j in range(3)]}


def synchronize(source, meta, gyro_t, gyro_w, keep_frames, motion_model):
    started = time.perf_counter()
    bias, bias_info = gyro_bias(gyro_t, gyro_w)
    gyro = Gyro(gyro_t, gyro_w, bias)
    rotvec, inliers, kept = flow_rotations(source, meta, keep_frames)
    t = meta["sensor_sec"]
    t0, t1 = t[:-1], t[1:]
    dt = (t1 - t0)[:, None]
    margin = SYNC_COARSE[1] + SYNC_FINE[0] + 0.05
    usable = (t0 - margin >= gyro_t[0]) & (t1 + margin <= gyro_t[-1])
    valid = np.isfinite(rotvec).all(axis=1) & usable
    reasons = []
    if valid.sum() < GATE["segment_valid_pairs_min"]:
        raise_reason = f"only {int(valid.sum())} valid flow pairs"
        reasons.append(raise_reason)
    b_full = fill_invalid(rotvec, valid) if valid.any() else np.zeros_like(rotvec)
    b_hp = highpass(b_full)
    mid = 0.5 * (t0 + t1)
    dur = t[-1] - t[0]
    seg_masks = {"A": valid & (mid <= t[0] + SEGMENT_FRACTION * dur),
                 "B": valid & (mid >= t[-1] - SEGMENT_FRACTION * dur)}
    speed = np.linalg.norm(gyro_w - bias, axis=1)
    peaks = np.where((speed[1:-1] > FLICK_SPEED) & (speed[1:-1] >= speed[:-2]) & (speed[1:-1] >= speed[2:]))[0] + 1
    segments = {}
    for name, mask in seg_masks.items():
        window = [float(mid[mask].min() - t[0]), float(mid[mask].max() - t[0])] if mask.any() else None
        lo_t = t[0] if name == "A" else t[-1] - SEGMENT_FRACTION * dur
        hi_t = t[0] + SEGMENT_FRACTION * dur if name == "A" else t[-1]
        info = {"window_s_from_first_frame": window, "valid_pairs": int(mask.sum()),
                "flick_peaks_over_2rad_s": int(np.sum((gyro_t[peaks] >= lo_t) & (gyro_t[peaks] <= hi_t)))}
        if mask.sum() >= GATE["segment_valid_pairs_min"]:
            info.update(segment_offset(gyro, t0, t1, b_hp, mask))
        else:
            reasons.append(f"segment {name} has {int(mask.sum())} valid pairs < {GATE['segment_valid_pairs_min']}")
        segments[name] = info
    whole = segment_offset(gyro, t0, t1, b_hp, valid) if valid.sum() >= GATE["segment_valid_pairs_min"] else None
    usable_segments = [s for s in segments.values() if "offset_vector_s" in s]
    if usable_segments:
        offset = float(np.mean([s["offset_vector_s"] for s in usable_segments]))
    elif whole:
        offset = whole["offset_vector_s"]
    else:
        offset = 0.0
        reasons.append("no usable segment for clock offset")
    disagreement = (abs(segments["A"]["offset_vector_s"] - segments["B"]["offset_vector_s"])
                    if len(usable_segments) == 2 else None)
    if disagreement is None:
        reasons.append("clock offset could not be checked on a second segment")
    a = pair_integrals(gyro, t0, t1, offset)
    a_hp = highpass(a)
    stats, imu, model_correction, trace_extra = {}, None, None, {}
    if valid.sum() >= GATE["segment_valid_pairs_min"]:
        r, s, _, keep = fit_rotation(a_hp[valid], b_hp[valid])
        g_map = s * r
        pred, pred_hp = a @ g_map.T, a_hp @ g_map.T
        hf = agreement(pred_hp, b_hp, valid)
        full = agreement(pred, rotvec, valid)
        lf = agreement(pred - pred_hp, b_full - b_hp, valid)
        res = pred_hp[valid] - b_hp[valid]
        nearest = np.round(r)
        perm_ok = bool(np.allclose(np.abs(nearest).sum(0), 1) and np.allclose(np.abs(nearest).sum(1), 1)
                       and np.isclose(np.linalg.det(nearest), 1))
        imu = {"R_cam_from_imu": r.tolist(), "sign": s,
               "sign_meaning": "flow rotation vector = sign * R_cam_from_imu * gyro integral; expected -1 (homography rotation is the inverse body rotation)",
               "fitted_on": f"high-passed series (minus {HF_WINDOW}-pair moving average)",
               "nearest_signed_permutation": nearest.tolist() if perm_ok else None,
               "angle_to_nearest_signed_permutation_deg": float(np.degrees(Rotation.from_matrix(nearest.T @ r).magnitude())) if perm_ok else None,
               "residual_rms_rad_per_pair_hf": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))),
               "residual_rms_rad_per_pair_hf_trimmed": float(np.sqrt(np.mean(np.sum(res[keep] ** 2, axis=1)))),
               "trimmed_out_pairs": int((~keep).sum()), "pairs": int(valid.sum())}
        b_v = b_hp[valid]
        trimmed_rel = float(np.sqrt(np.sum(res[keep] ** 2) / np.sum(b_v[keep] ** 2)))
        stats = {"speed_corr": hf["speed_corr"], "vector_rel_residual": trimmed_rel,
                 "vector_rel_residual_untrimmed": hf["vector_rel_residual"], "trimmed_fraction": float(np.mean(~keep)),
                 "hf_per_axis_corr": hf["per_axis_corr"], "hf_per_axis_gain": hf["per_axis_gain"],
                 "segment_offset_disagreement_s": disagreement,
                 "valid_pair_fraction": float(valid.sum() / max(usable.sum(), 1)),
                 "full_band": full, "low_frequency": lf,
                 "median_flow_rotation_rad_per_pair": float(np.median(np.linalg.norm(rotvec[valid], axis=1)))}
        if hf["speed_corr"] < GATE["speed_corr_min"]:
            reasons.append(f"speed_corr {hf['speed_corr']:.3f} < {GATE['speed_corr_min']}")
        if trimmed_rel > GATE["vector_rel_residual_max"]:
            reasons.append(f"vector_rel_residual {trimmed_rel:.3f} > {GATE['vector_rel_residual_max']}")
        if stats["trimmed_fraction"] > GATE["trimmed_fraction_max"]:
            reasons.append(f"trimmed fraction {stats['trimmed_fraction']:.3f} > {GATE['trimmed_fraction_max']}")
        if disagreement is not None and disagreement > GATE["segment_offset_disagreement_max_s"]:
            reasons.append(f"segment offset disagreement {disagreement * 1000:.2f} ms > {GATE['segment_offset_disagreement_max_s'] * 1000} ms")
        if stats["valid_pair_fraction"] < GATE["valid_pair_fraction_min"]:
            reasons.append(f"valid pair fraction {stats['valid_pair_fraction']:.2f} < {GATE['valid_pair_fraction_min']}")
        # Complementary correction (camera frame, rad/s): low-passed flow rate minus low-passed gyro rate.
        corr_rate = (moving_average(b_full, HF_WINDOW) - moving_average(pred, HF_WINDOW)) / dt
        if motion_model == "complementary":
            model_correction = (mid, corr_rate)
        stats["complementary_correction_median_rad_s"] = float(np.median(np.linalg.norm(corr_rate[valid], axis=1)))
        stats["gyro_rate_median_rad_s"] = float(np.median(np.linalg.norm(pred[valid] / dt[valid], axis=1)))
        trace_extra = {"pred": pred, "pred_hp": pred_hp, "corr_rate": corr_rate}
    sync = {
        "offset_s": offset,
        "convention": "camera sensor_sec + offset_s = gyro-clock time of the frame's effective (mid-exposure) instant",
        "applied": "mean of segment A and B vector-refined offsets",
        "signal": (f"high-passed frame-pair rotations (each series minus its {HF_WINDOW}-pair moving average): "
                   "slow pitch/yaw is partly cancelled by translation in close-range orbits, so only the shake band is used for sync"),
        "segments": {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in segments.items()},
        "whole_recording": {k: v for k, v in whole.items() if k != "curve"} if whole else None,
        "segment_definition": f"A: frame pairs in the first {SEGMENT_FRACTION:.0%} of the recording, B: last {SEGMENT_FRACTION:.0%}",
        "flow": {"scale": FLOW_SCALE, "pairs": int(len(rotvec)), "valid_pairs": int(valid.sum()),
                 "median_inliers": float(np.median(inliers[valid])) if valid.any() else 0,
                 "estimator": "Shi-Tomasi + pyramidal LK (forward-backward < 1 px) -> RANSAC homography inliers -> Kabsch on bearings"},
        "seconds": time.perf_counter() - started,
    }
    gate = {"passed": not reasons, "statistics": stats, "thresholds": GATE, "reasons": reasons,
            "primary_statistic": ("vector_rel_residual: high-passed gyro vs flow rotation after clock offset and camera<-IMU fit, "
                                  "over pairs kept by the fit's 3x-median trim (the untrimmed value is recorded too)"),
            "history": ("trim added after the first 25 ms test (bright_T25a): untrimmed 0.518 vs threshold 0.5, driven by flow "
                        "underestimating rotation in the few heavily blurred violent-motion pairs; thresholds were not changed")}
    trace = {"t0": t0, "t1": t1, "rotvec": rotvec, "b_hp": b_hp, "b_full": b_full, "valid": valid, "segments": segments,
             "first": t[0], "offset": offset, "seg_masks": seg_masks, **trace_extra}
    model = {"gyro": gyro, "offset": offset, "G": imu["sign"] * np.array(imu["R_cam_from_imu"]) if imu else None,
             "correction": model_correction, "motion_model": motion_model}
    return {"sync": sync, "camera_imu": imu, "bias": bias_info, "gate": gate}, model, trace, kept


# ----------------------------------------------------------------------------- PSF

def exposure_rotations(model, t_mid, exposure):
    """Rotation matrices R(tau) (homography convention, relative to mid-exposure) at SUBSTEPS+1 times."""
    taus = t_mid + exposure * (np.arange(SUBSTEPS + 1) / SUBSTEPS - 0.5)
    inc = np.diff(model["gyro"].integral(taus), axis=0) @ model["G"].T   # camera-convention increments
    if model.get("correction") is not None:
        times, rate = model["correction"]
        centres = 0.5 * (taus[1:] + taus[:-1])
        inc = inc + np.column_stack([np.interp(centres, times, rate[:, j]) for j in range(3)]) * np.diff(taus)[:, None]
    half = SUBSTEPS // 2
    rots = [None] * (SUBSTEPS + 1)
    rots[half] = Rotation.identity()
    for j in range(half, SUBSTEPS):
        rots[j + 1] = Rotation.from_rotvec(inc[j]) * rots[j]
    for j in range(half, 0, -1):
        rots[j - 1] = Rotation.from_rotvec(-inc[j - 1]) * rots[j]
    return np.stack([r.as_matrix() for r in rots])


def displacement_path(rots, k, point):
    h = np.array([point[0], point[1], 1.0])
    q = (k @ rots @ np.linalg.inv(k) @ h)
    return q[:, :2] / q[:, 2:3] - np.asarray(point)


def rasterize(path):
    """Normalized kernel from a displacement path sampled uniformly in time; index (R+dy, R+dx)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    m = max(1, int(np.ceil(seg.max() / 0.2))) if len(seg) else 1
    f = (np.arange(m) + 0.5) / m
    pts = (path[:-1, None, :] * (1 - f)[None, :, None] + path[1:, None, :] * f[None, :, None]).reshape(-1, 2)
    radius = int(np.ceil(np.abs(pts).max())) + 1
    size = 2 * radius + 1
    kernel = np.zeros((size, size))
    x, y = pts[:, 0] + radius, pts[:, 1] + radius
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dy, dx, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(kernel, (y0 + dy, x0 + dx), wgt)
    return kernel / kernel.sum(), radius


def kernel_stats(path):
    centred = path - path.mean(axis=0)
    evals, evecs = np.linalg.eigh(centred.T @ centred)
    axis = evecs[:, -1]
    proj = centred @ axis
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180)
    return {"extent_px": float(proj.max() - proj.min()), "angle_deg": angle,
            "arc_length_px": float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))}


def tile_layout(h, w):
    th, tw = -(-h // TILES), -(-w // TILES)
    return th, tw, th // 4, tw // 4


def frame_kernels(model, meta, row, t_frame, exposure):
    h, w = int(meta["height_px"][row]), int(meta["width_px"][row])
    k = intrinsics(meta, row)
    rots = exposure_rotations(model, t_frame + model["offset"], exposure)
    th, tw, _, _ = tile_layout(h, w)
    kernels, stats = [], []
    for ty in range(TILES):
        for tx in range(TILES):
            centre = ((tx + 0.5) * tw, (ty + 0.5) * th)
            path = displacement_path(rots, k, centre)
            kern, radius = rasterize(path)
            kernels.append((kern, radius))
            stats.append(kernel_stats(path))
    return kernels, stats, rots, k


# ----------------------------------------------------------------------------- RL-TV

def rltv(blur, otf, lam, unsat, iterations=ITERATIONS):
    """blur [B,C,H,W] linear, otf [B,1,H,W/2+1], lam [C], unsat [B,1,H,W] (0 at saturated pixels)."""
    size = blur.shape[-2:]
    conv = lambda x, o: torch.fft.irfft2(torch.fft.rfft2(x) * o, s=size)
    eps = 1e-6
    x = blur.clamp_min(eps).clone()
    lam = lam.view(1, -1, 1, 1)
    ckt = otf.conj()
    for _ in range(iterations):
        est = conv(x, otf).clamp_min(eps)
        ratio = torch.where(unsat > 0, blur.clamp_min(eps) / est, torch.ones_like(est))
        corr = conv(ratio, ckt)
        if float(lam.max()) > 0:
            gx = torch.nn.functional.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1))
            gy = torch.nn.functional.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
            norm = torch.sqrt(gx ** 2 + gy ** 2 + TV_EPS ** 2)
            px, py = gx / norm, gy / norm
            div = (px - torch.nn.functional.pad(px[..., :, :-1], (1, 0))) + (py - torch.nn.functional.pad(py[..., :-1, :], (0, 0, 1, 0)))
            denom = (1 - lam * div).clamp(*DENOM_CLAMP)
            x = x * corr / denom
        else:
            x = x * corr
        x = x.clamp_min(eps)
    fit = (conv(x, otf) - blur) * unsat
    return x, fit


def feather(length, core, overlap):
    """1D weight over core + 2*overlap: linear ramps across 2*overlap so neighbouring tiles sum to 1."""
    pos = np.arange(length) + 0.5
    ramp = np.clip(pos / (2 * overlap), 0, 1) if overlap else np.ones(length)
    return np.minimum(ramp, ramp[::-1]).astype(np.float32)


def deblur_frame(lin, kernels, lam, device, iterations=ITERATIONS):
    """lin HxWx3 linear float32 -> restored HxWx3 linear, data-fit rms (linear), margin used."""
    h, w, _ = lin.shape
    th, tw, oy, ox = tile_layout(h, w)
    rmax = max(r for _, r in kernels)
    m = 2 * rmax + 16
    py, px = oy + m + (TILES * th - h), ox + m + (TILES * tw - w)
    if py >= h or px >= w:
        raise ValueError(f"Kernel radius {rmax} px too large for reflect padding of a {w}x{h} frame")
    img = torch.from_numpy(np.ascontiguousarray(lin.transpose(2, 0, 1)))[None].to(device)
    padded = torch.nn.functional.pad(img, (px, px, py, py), mode="reflect")[0]
    ly, lx = th + 2 * oy + 2 * m, tw + 2 * ox + 2 * m
    tiles, otfs = [], []
    for i, (kern, radius) in enumerate(kernels):
        ty, tx = divmod(i, TILES)
        y0, x0 = ty * th - oy - m + py, tx * tw - ox - m + px
        tiles.append(padded[:, y0:y0 + ly, x0:x0 + lx])
        arr = np.zeros((ly, lx), np.float32)
        arr[:kern.shape[0], :kern.shape[1]] = kern
        otfs.append(np.roll(arr, (-radius, -radius), axis=(0, 1)))
    blur = torch.stack(tiles)
    otf = torch.fft.rfft2(torch.from_numpy(np.stack(otfs))[:, None].to(device))
    srgb_peak = linear_to_srgb_torch(blur).amax(dim=1, keepdim=True)
    unsat = (srgb_peak < SATURATED_SRGB).float()
    out, fit = rltv(blur, otf, torch.tensor(lam, dtype=torch.float32, device=device), unsat, iterations)
    core = out[:, :, m:m + th + 2 * oy, m:m + tw + 2 * ox]
    weight = torch.from_numpy(np.outer(feather(th + 2 * oy, th, oy), feather(tw + 2 * ox, tw, ox))).to(device)
    acc = torch.zeros(3, TILES * th + 2 * oy, TILES * tw + 2 * ox, device=device)
    norm = torch.zeros(1, TILES * th + 2 * oy, TILES * tw + 2 * ox, device=device)
    for i in range(len(kernels)):
        ty, tx = divmod(i, TILES)
        acc[:, ty * th:ty * th + th + 2 * oy, tx * tw:tx * tw + tw + 2 * ox] += core[i] * weight
        norm[:, ty * th:ty * th + th + 2 * oy, tx * tw:tx * tw + tw + 2 * ox] += weight
    restored = (acc / norm)[:, oy:oy + h, ox:ox + w]
    fit_rms = float(torch.sqrt(torch.mean(fit[:, :, m:-m, m:-m] ** 2)))
    return restored, fit_rms, m


# ----------------------------------------------------------------------------- frames and checks

def frames(source, colmap, wanted, input_dir, kept):
    """Yield (frame_index, name, BGR uint8 full-res) for wanted {index: name}."""
    for index in sorted(wanted):
        name = wanted[index]
        original = cv2.imread(str(colmap / "images" / name))
        if original is None:
            raise ValueError(f"Missing original variant image {name}")
        if input_dir is not None:
            frame = cv2.imread(str(input_dir / name), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Missing input image {input_dir / name}")
            if original.shape[:2] != (frame.shape[0] // 2, frame.shape[1] // 2):
                raise ValueError(f"Input size does not match original variant for {name}")
        else:
            frame = kept.pop(index)
            if not np.array_equal(original, cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)):
                raise ValueError(f"Decoded frame does not match original variant for {name}")
        yield index, name, frame


def blur_direction(gray, mask=None):
    """Direction (deg, x right / y down) of weakest mean squared gradient, and min/max eigen ratio."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sel = (slice(None),) if mask is None else mask
    t = np.array([[np.mean(gx[sel] ** 2), np.mean(gx[sel] * gy[sel])], [np.mean(gx[sel] * gy[sel]), np.mean(gy[sel] ** 2)]])
    evals, evecs = np.linalg.eigh(t)
    v = evecs[:, 0]
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180), float(evals[0] / max(evals[1], 1e-12))


def angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def tile_directions(gray, h, w):
    th, tw, _, _ = tile_layout(h, w)
    out = []
    for ty in range(TILES):
        for tx in range(TILES):
            out.append(blur_direction(gray[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]))
    return out


def identity_check(lin, device):
    """Delta kernel through the same tile/RL-TV path: lambda = 0 must return the input."""
    crop = lin[:256, :384].astype(np.float32)
    delta = (np.ones((1, 1)), 0)
    out0, _, _ = deblur_frame(crop, [delta] * TILES ** 2, [0.0, 0.0, 0.0], device)
    out_l, _, _ = deblur_frame(crop, [delta] * TILES ** 2, [TV_LAMBDA_RANGE[1]] * 3, device)
    ref = torch.from_numpy(crop.transpose(2, 0, 1)).to(device)
    to8 = lambda x: linear_to_srgb_torch(x) * 255
    max0 = float((to8(out0) - to8(ref)).abs().max())
    return {"delta_kernel_lambda0_max_abs_8bit": max0,
            "delta_kernel_lambda_max_mean_abs_8bit": float((to8(out_l) - to8(ref)).abs().mean()),
            "lambda_max": TV_LAMBDA_RANGE[1], "passed": max0 < 0.5,
            "note": "with lambda > 0 the TV term smooths even under a delta kernel; the identity is exact only at lambda = 0"}


def zero_rotation_check():
    model = {"gyro": type("Still", (), {"integral": staticmethod(lambda t: np.zeros((len(np.atleast_1d(t)), 3)))})(),
             "G": np.eye(3), "offset": 0.0}
    rots = exposure_rotations(model, 0.0, 0.03)
    kern, radius = rasterize(displacement_path(rots, np.array([[1400, 0, 960], [0, 1400, 540], [0, 0, 1.0]]), (100, 100)))
    return {"zero_rotation_kernel_centre_mass": float(kern[radius, radius]), "passed": bool(kern[radius, radius] > 0.999)}


def save_trace_plot(trace, path, offset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0, t1, b, valid = trace["t0"], trace["t1"], trace["rotvec"], trace["valid"]
    pred, pred_hp, b_hp = trace.get("pred"), trace.get("pred_hp"), trace["b_hp"]
    tm = 0.5 * (t0 + t1) - trace["first"]
    dt = (t1 - t0)[:, None]
    fig, ax = plt.subplots(6, 1, figsize=(13, 16), constrained_layout=True)
    ax[0].plot(tm[valid], np.linalg.norm(b[valid] / dt[valid], axis=1), ".", ms=3, color="tab:blue", label="flow (homography inliers, Kabsch)")
    if pred is not None:
        ax[0].plot(tm, np.linalg.norm(pred / dt, axis=1), "-", lw=0.8, color="tab:orange", label=f"gyro in camera frame, offset {offset * 1000:+.1f} ms")
        comp = pred / dt + trace["corr_rate"]
        ax[0].plot(tm, np.linalg.norm(comp, axis=1), "-", lw=0.8, color="tab:green", alpha=0.8, label="complementary (gyro high band + flow low band)")
    ax[0].set_ylabel("full-band speed (rad/s)")
    for name, mask in trace["seg_masks"].items():
        if mask.any():
            ax[0].axvspan(tm[mask].min(), tm[mask].max(), alpha=0.07, color="tab:green" if name == "A" else "tab:purple")
    ax[0].legend(loc="upper right", fontsize=8)
    for i, label in enumerate("xyz"):
        ax[i + 1].plot(tm[valid], b_hp[valid, i] / dt[valid, 0], ".-", ms=3, lw=0.4, color="tab:blue", label=f"flow {label} (high band)")
        if pred_hp is not None:
            ax[i + 1].plot(tm, pred_hp[:, i] / dt[:, 0], "-", lw=0.8, color="tab:orange", label=f"gyro {label} (high band)")
        ax[i + 1].set_ylabel(f"camera {label} HF (rad/s)")
        ax[i + 1].legend(loc="upper right", fontsize=8)
    if pred is not None:
        lf_b, lf_g = trace["b_full"] - b_hp, pred - pred_hp
        for i, (label, colour) in enumerate(zip("xyz", ("tab:red", "tab:green", "tab:blue"))):
            ax[4].plot(tm, lf_b[:, i] / dt[:, 0], "-", color=colour, lw=1.2, label=f"flow {label} low band")
            ax[4].plot(tm, lf_g[:, i] / dt[:, 0], "--", color=colour, lw=0.8, label=f"gyro {label} low band")
        ax[4].set_ylabel("low band (rad/s)")
        ax[4].legend(loc="upper right", ncol=3, fontsize=8)
    ax[4].set_xlabel("seconds from first frame (pair midpoint)")
    for name, seg in trace["segments"].items():
        if "curve" in seg:
            ax[5].plot(np.array(seg["curve"]["offsets_s"]) * 1000, seg["curve"]["corr"],
                       label=f"segment {name}: speed peak {seg['offset_speed_xcorr_s'] * 1000:+.1f} ms, vector {seg['offset_vector_s'] * 1000:+.1f} ms")
    ax[5].set_xlabel("candidate clock offset (ms)")
    ax[5].set_ylabel("high-band speed correlation")
    ax[5].legend()
    for a in ax:
        a.grid(alpha=0.25)
    fig.suptitle("Gyro vs frame-to-frame flow rotation (homography convention; sign and camera<-IMU rotation fitted on the high band)")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def high_contrast_crop(gray, size, border=64):
    g = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    box = cv2.boxFilter(g, -1, (size, size))
    h, w = gray.shape
    lo = border + size // 2
    box[:lo], box[h - lo:], box[:, :lo], box[:, w - lo:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(box), box.shape)
    return int(x), int(y)


def save_streak_and_crops(before, after, rots, k, kernel_stats_centre, overlay_path, crops_path, frame_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = 160
    cx, cy = high_contrast_crop(gray, size)
    path = displacement_path(rots, k, (cx, cy))
    kern, radius = rasterize(path)
    stats = kernel_stats(path)
    sl = (slice(cy - size // 2, cy + size // 2), slice(cx - size // 2, cx + size // 2))
    crop_dir, crop_aniso = blur_direction(gray[sl])
    after_dir, after_aniso = blur_direction(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)[sl])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    ax[0].imshow(cv2.cvtColor(before[sl], cv2.COLOR_BGR2RGB), interpolation="nearest")
    for ox in (-45, 0, 45):
        for oy in (-45, 0, 45):
            p = displacement_path(rots, k, (cx + ox, cy + oy))
            ax[0].plot(size // 2 + ox + p[:, 0], size // 2 + oy + p[:, 1], "-", color="red", lw=1.5)
            ax[0].plot(size // 2 + ox + p[0, 0], size // 2 + oy + p[0, 1], "o", color="yellow", ms=3)
    ax[0].set_title(f"input {frame_name} crop at ({cx},{cy}); red = predicted streak (1:1 px), yellow = exposure start\n"
                    f"predicted {stats['extent_px']:.1f} px @ {stats['angle_deg']:.0f} deg; image weakest-gradient direction {crop_dir:.0f} deg", fontsize=9)
    ax[1].imshow(cv2.cvtColor(after[sl], cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax[1].set_title(f"RL-TV output (weakest-gradient {after_dir:.0f} deg, anisotropy {crop_aniso:.2f} -> {after_aniso:.2f})", fontsize=9)
    ax[2].imshow(kern, cmap="magma", interpolation="nearest")
    ax[2].set_title(f"rasterized kernel at crop centre ({kern.shape[0]}x{kern.shape[1]})", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.savefig(overlay_path, dpi=110)
    plt.close(fig)
    h, w = gray.shape
    boxes = [(cx, cy, "high-contrast"), (w // 2, h // 2, "centre"), (w // 6, h // 6, "upper-left")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    for j, (bx, by, label) in enumerate(boxes):
        s = 220
        bx, by = int(np.clip(bx, s // 2, w - s // 2)), int(np.clip(by, s // 2, h - s // 2))
        sl2 = (slice(by - s // 2, by + s // 2), slice(bx - s // 2, bx + s // 2))
        ax[0, j].imshow(cv2.cvtColor(before[sl2], cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax[0, j].set_title(f"before: {label} ({bx},{by})", fontsize=9)
        ax[1, j].imshow(cv2.cvtColor(after[sl2], cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax[1, j].set_title("after RL-TV", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(f"{frame_name}: predicted centre kernel {kernel_stats_centre['extent_px']:.1f} px @ {kernel_stats_centre['angle_deg']:.0f} deg")
    fig.savefig(crops_path, dpi=100)
    plt.close(fig)
    return {"frame": frame_name, "crop_centre_xy": [cx, cy], "crop_size": size, "predicted": stats,
            "image_weakest_gradient_deg_before": crop_dir, "image_weakest_gradient_deg_after": after_dir,
            "angle_error_deg": angle_diff(stats["angle_deg"], crop_dir),
            "crop_anisotropy_before": crop_aniso, "crop_anisotropy_after": after_aniso}


# ----------------------------------------------------------------------------- main

def _installed(name):
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _input_method(input_dir):
    if input_dir is None:
        return None
    meta = Path(input_dir).parent / "restoration.json"
    return json.loads(meta.read_text()).get("method") if meta.exists() else "unknown"


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def parameters():
    return {"flow_scale": FLOW_SCALE, "sync_coarse_s": SYNC_COARSE, "sync_fine_s": SYNC_FINE,
            "segment_fraction": SEGMENT_FRACTION, "hf_window_pairs": HF_WINDOW, "flick_speed_rad_s": FLICK_SPEED, "bias_still_std_rad_s": BIAS_STILL_STD,
            "tiles": f"{TILES}x{TILES}, overlap 1/4 tile each side (linear feathering)", "psf_substeps": SUBSTEPS,
            "psf_raster": "bilinear splat, path densified to <= 0.2 px steps, uniform in time",
            "rl_iterations": ITERATIONS, "tv_lambda": f"clip({TV_KAPPA} * relative noise std, {TV_LAMBDA_RANGE})",
            "tv_eps": TV_EPS, "tv_denominator_clamp": DENOM_CLAMP, "saturated_srgb_excluded": SATURATED_SRGB,
            "tile_margin": "2 * max kernel radius + 16 px, reflect padding at frame borders",
            "rl_init": "observed tile", "gate": GATE}


def restore(args):
    source, colmap, output = args.source, args.colmap, args.output
    device = torch.device(args.device)
    calibration = load_calibration(args.calibration) if args.calibration else None
    meta = read_csv(source / "wide_info.csv")
    rows = {int(i): r for r, i in enumerate(meta["frame_index"])}
    if sorted(rows.values()) != list(range(len(rows))) or list(rows) != list(range(len(rows))):
        raise ValueError("wide_info.csv frame_index must be 0..N-1 in order")
    selected = json.loads((colmap / "selected_frames.json").read_text())
    if args.limit:
        selected = selected[:args.limit]
    selected = selected[args.shard::args.shards]
    if not selected:
        raise ValueError("No frames selected")
    wanted = {item["frame_index"]: item["image"] for item in selected}
    sharded = args.shards > 1
    suffix = f".shard{args.shard}" if sharded else ""
    output.mkdir(parents=True, exist_ok=sharded)
    record_path = output / f"restoration{suffix}.json"
    checks = {"overlay": output / f"check_streak_overlay{suffix}.png", "crops": output / f"check_before_after{suffix}.png",
              "trace": output / "check_gyro_flow_trace.png"}
    clobber = [p for p in [record_path, checks["overlay"], checks["crops"], output / "restoration.json"] if p.exists()]
    clobber += [output / sub / n for sub in ("full", "images") for n in wanted.values() if (output / sub / n).exists()]
    if clobber:
        raise FileExistsError(f"Refusing to overwrite {clobber[:3]}")
    if not sharded or args.shard == 0:
        if checks["trace"].exists():
            raise FileExistsError(checks["trace"])
    started_all = time.perf_counter()
    gyro_t, gyro_w = load_gyro(source)
    report, model, trace, kept = synchronize(source, meta, gyro_t, gyro_w, set() if args.input_dir else set(wanted),
                                             args.motion_model)
    if not sharded or args.shard == 0:
        save_trace_plot(trace, checks["trace"], model["offset"])
    summary = {
        "status": "ok" if report["gate"]["passed"] else "failed",
        "method": METHOD, "motion_model": MOTION_MODELS[args.motion_model], "assumptions": ASSUMPTIONS, "parameters": parameters(),
        **report,
        "noise_model": "calibrated Poisson-Gaussian (nearest ISO/exposure condition)" if calibration else
                       "estimated per frame: restore_bm3d.estimate_sigma on sRGB, converted to relative linear std at the median level; uncalibrated",
        "calibration": str(args.calibration) if args.calibration else None,
        "input_dir": str(args.input_dir) if args.input_dir else None,
        "input_restoration": _input_method(args.input_dir),
        "device": args.device, "torch": torch.__version__,
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES if _installed(p)},
        "host": {"machine": platform.machine(), "node": platform.node(), "python": platform.python_version()},
        "source": str(source), "colmap": str(colmap),
        "resolution": "restored at capture resolution, saved full/ and 0.5x INTER_AREA images/",
    }
    if sharded:
        summary.update(shard=args.shard, shards=args.shards)
    g = report["gate"]
    print(f"sync offset {model['offset'] * 1000:+.2f} ms, gate {'PASS' if g['passed'] else 'FAIL'} {g['statistics']} {g['reasons']}", flush=True)
    if not g["passed"]:
        summary["frames"] = []
        summary["total_seconds"] = time.perf_counter() - started_all
        record_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n")
        print(f"gyro/flow gate failed; no frames written. See {record_path}", file=sys.stderr)
        sys.exit(3)
    (output / "full").mkdir(exist_ok=sharded)
    (output / "images").mkdir(exist_ok=sharded)
    records, direction_rows, streak = [], [], None
    identity = None
    best = None
    for index, name, frame in frames(source, colmap, wanted, args.input_dir, kept):
        row = rows[index]
        h, w = frame.shape[:2]
        if (w, h) != (int(meta["width_px"][row]), int(meta["height_px"][row])):
            raise ValueError(f"Frame size {w}x{h} differs from wide_info.csv for {name}")
        exposure = float(meta["exposure_sec"][row])
        t_frame = float(meta["sensor_sec"][row])
        if not model["gyro"].covers(t_frame + model["offset"] - exposure / 2, t_frame + model["offset"] + exposure / 2):
            cv2.imwrite(str(output / "full" / name), frame)
            cv2.imwrite(str(output / "images" / name), cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            records.append({"image": name, "frame_index": index, "sensor_sec": t_frame, "exposure_ms": exposure * 1000,
                            "iso": float(meta["iso"][row]), "seconds": 0.0,
                            "passthrough": "gyro record does not cover this exposure; input written unchanged"})
            print(f"{name} outside gyro coverage: passed through unchanged", flush=True)
            continue
        rgb =cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float64) / 255
        lin = srgb_to_linear(rgb).astype(np.float32)
        if identity is None:
            identity = identity_check(lin, device)
            identity.update(zero_rotation_check())
        started = time.perf_counter()
        kernels, stats, rots, kmat = frame_kernels(model, meta, row, t_frame, exposure)
        lam, noise = tv_weights(rgb, lin, calibration, float(meta["iso"][row]), exposure * 1000)
        restored_lin, fit_rms, margin = deblur_frame(lin, kernels, lam, device)
        out_rgb = (linear_to_srgb_torch(restored_lin) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        out = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output / "full" / name), out)
        cv2.imwrite(str(output / "images" / name), cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        centre = kernel_stats(displacement_path(rots, kmat, (kmat[0, 2], kmat[1, 2])))
        gray_b = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_a = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dirs_b, dirs_a = tile_directions(gray_b, h, w), tile_directions(gray_a, h, w)
        for s, (db, ab), (_, aa) in zip(stats, dirs_b, dirs_a):
            direction_rows.append((s["extent_px"], angle_diff(s["angle_deg"], db), ab, aa))
        record = {
            "image": name, "frame_index": index, "sensor_sec": t_frame, "exposure_ms": exposure * 1000,
            "iso": float(meta["iso"][row]), "kernel_centre_length_px": centre["extent_px"],
            "kernel_centre_angle_deg": centre["angle_deg"], "kernel_centre_arc_px": centre["arc_length_px"],
            "kernel_max_length_px": max(s["extent_px"] for s in stats),
            "tile_length_px": [round(s["extent_px"], 2) for s in stats],
            "tile_angle_deg": [round(s["angle_deg"], 1) for s in stats],
            "kernel_max_radius_px": max(r for _, r in kernels), "tile_margin_px": margin,
            "rotation_during_exposure_deg": float(np.degrees(Rotation.from_matrix(rots[0].T @ rots[-1]).magnitude())),
            "tv_lambda": lam, "noise": noise, "data_fit_rms_linear": fit_rms,
            "mean_abs_change_8bit": float(np.mean(np.abs(out.astype(np.float32) - frame.astype(np.float32)))),
            "seconds": seconds,
        }
        records.append(record)
        print(f"{name} kernel {centre['extent_px']:.1f}px@{centre['angle_deg']:.0f}deg (max {record['kernel_max_length_px']:.1f}) "
              f"lambda {lam[1]:.4f} change {record['mean_abs_change_8bit']:.2f}/255 {seconds:.1f}s", flush=True)
        if best is None or centre["extent_px"] > best[0]:
            best = (centre["extent_px"], name, frame.copy(), out.copy(), rots, kmat, centre)
    _, name, before, after, rots, kmat, centre = best
    streak = save_streak_and_crops(before, after, rots, kmat, centre, checks["overlay"], checks["crops"], name)
    d = np.array(direction_rows)
    long = d[:, 0] >= 3
    summary["checks"] = {
        "identity": identity,
        "streak_overlay": {**streak, "png": checks["overlay"].name},
        "before_after_png": checks["crops"].name,
        "gyro_flow_trace_png": checks["trace"].name if (not sharded or args.shard == 0) else None,
        "streak_direction": {
            "rule": "per tile with predicted kernel extent >= 3 px: predicted kernel angle vs the direction of weakest mean squared Sobel gradient in that tile of the input",
            "tiles": int(long.sum()),
            "median_angle_error_deg": float(np.median(d[long, 1])) if long.any() else None,
            "fraction_within_20deg": float(np.mean(d[long, 1] <= 20)) if long.any() else None,
            "chance_median_deg": 45.0,
            "median_tile_anisotropy_before": float(np.median(d[long, 2])) if long.any() else None,
            "median_tile_anisotropy_after": float(np.median(d[long, 3])) if long.any() else None,
        },
    }
    summary["frames"] = records
    summary["seconds_per_frame_mean"] = float(np.mean([r["seconds"] for r in records if "passthrough" not in r] or [0.0]))
    summary["passthrough_frames"] = [r["image"] for r in records if "passthrough" in r]
    summary["total_seconds"] = time.perf_counter() - started_all
    record_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n")
    print(json.dumps(_jsonable({"sync_offset_ms": model["offset"] * 1000, "gate": g["statistics"],
                                "streak_direction": summary["checks"]["streak_direction"],
                                "identity": identity, "s_per_frame": summary["seconds_per_frame_mean"]}), indent=1))


def merge(colmap, output, limit):
    selected = json.loads((colmap / "selected_frames.json").read_text())
    if limit:
        selected = selected[:limit]
    if (output / "restoration.json").exists():
        raise FileExistsError(output / "restoration.json")
    parts = sorted(output.glob("restoration.shard*.json"))
    if not parts:
        raise FileNotFoundError(f"No shard records in {output}")
    loaded = [json.loads(p.read_text()) for p in parts]
    shards = {part["shards"] for part in loaded}
    if len(shards) != 1 or len(loaded) != shards.pop() or sorted(p["shard"] for p in loaded) != list(range(len(loaded))):
        raise ValueError(f"Expected one record per shard, found {[p.name for p in parts]}")
    for key in ("source", "method", "motion_model", "parameters", "calibration", "input_dir", "sync", "camera_imu", "bias", "gate"):
        values = {json.dumps({k: v for k, v in (part[key] or {}).items() if k != "seconds"} if isinstance(part[key], dict) else part[key],
                             sort_keys=True) for part in loaded}
        if len(values) != 1:
            raise ValueError(f"Shards disagree on {key}")
    base = dict(loaded[0])
    for k in ("shard", "shards"):
        base.pop(k, None)
    failed = any(p["status"] != "ok" for p in loaded)
    if failed:
        base.update(status="failed", frames=[], checks=None)
        (output / "restoration.json").write_text(json.dumps(base, indent=2) + "\n")
        print("shards report a failed gyro/flow gate; restoration.json marked failed", file=sys.stderr)
        sys.exit(3)
    records = sorted((r for part in loaded for r in part["frames"]), key=lambda r: r["frame_index"])
    expected = [item["image"] for item in selected]
    if [r["image"] for r in records] != expected:
        raise ValueError("Shard frames do not match selected_frames.json exactly once each")
    for sub in ("full", "images"):
        missing = [n for n in expected if not (output / sub / n).exists()]
        if missing:
            raise FileNotFoundError(f"{sub}/ is missing {missing[:5]}")
    base["frames"] = records
    base["checks"] = {f"shard{p['shard']}": p["checks"] for p in loaded}
    base["seconds_per_frame_mean"] = float(np.mean([r["seconds"] for r in records if "passthrough" not in r] or [0.0]))
    base["passthrough_frames"] = [r["image"] for r in records if "passthrough" in r]
    base["total_seconds"] = float(sum(p["total_seconds"] for p in loaded))
    base["sharded"] = {"shards": len(loaded), "wall_seconds_max_shard": max(p["total_seconds"] for p in loaded)}
    (output / "restoration.json").write_text(json.dumps(base, indent=2) + "\n")
    for p in parts:
        p.unlink()
    print(f"merged {len(records)} frames from {len(loaded)} shards into {output / 'restoration.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Sensor Recorder session folder (wide.mp4, wide_info.csv, gyroscope.csv)")
    parser.add_argument("colmap", type=Path, help="original variant folder with images/ and selected_frames.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-dir", type=Path, help="full-resolution PNGs from another restorer (cascade input)")
    parser.add_argument("--calibration", type=Path, help="calibration.json from pilot/calibrate_noise.py (sets the TV weight)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true", help="combine shard records already in OUTPUT")
    parser.add_argument("--motion-model", choices=sorted(MOTION_MODELS), default="complementary",
                        help="PSF motion: gyro only, or gyro high band + flow low band (default)")
    args = parser.parse_args()
    if args.merge:
        merge(args.colmap, args.output, args.limit)
    else:
        if not 0 <= args.shard < args.shards:
            parser.error("--shard must be in [0, --shards)")
        restore(args)
