"""BM3D-denoise the COLMAP-selected frames at capture resolution.

Uncalibrated variant: noise sigma is estimated per frame from the decoded sRGB
video frame (see estimate_sigma), not from the planned dark/flat-field
calibration and Anscombe transform. Output frames keep the original names and
are downsampled with the same INTER_AREA 0.5x resize as pilot/reconstruct_pilot.py,
so camera geometry and frame IDs match the original variant one-to-one.

Calibrated variant (--calibration calibration.json from pilot/calibrate_noise.py): each frame is
mapped to approximately linear light with the inverse sRGB curve, stabilized per channel with the
generalized Anscombe transform for the Poisson-Gaussian fit var = alpha * mu + sigma2 of its ISO and
exposure (nearest calibrated condition), denoised by BM3D at unit sigma, inverted with the
closed-form exact unbiased inverse (Makitalo & Foi 2013), and re-encoded with the sRGB curve.
mu is the raw linear mean (dark level included) unless the calibration declares
"mu_reference": "black_subtracted". Phone video is already tone-mapped, denoised and compressed,
so the noise model is an approximation; restoration.json records the condition used per frame.
When the condition has a per-frame fit (alpha_spatial/sigma2_spatial: variance about smooth shading,
which adds the noise frozen across frames by HEVC to the temporal variance) it is used instead of the
temporal fit (--noise-fit temporal forces the latter). The noise is coloured and correlated across RGB
after HEVC, so by default (--psd calibrated) the matching cross-spectra from the calibration's
nps_flat_<key>.npz (psd_total_cross with the per-frame fit, else psd_cross) are resized from 64x64 tiles
to the frame through their autocorrelation (Bartlett-tapered, so the PSD stays non-negative), mapped to
the opponent colour space with cross terms, normalised as bm3d_rgb does, and BM3D runs on the opponent
channels with that PSD. bm3d_rgb itself ignores cross-channel correlation, hence the explicit transform.
--psd white keeps the original bm3d_rgb(sigma_psd=1) call.

Cascades: --input-dir reads full-resolution PNGs from another restorer's full/ folder instead of
decoding wide.mp4 (size-checked only). wide_info.csv in SOURCE still supplies ISO and exposure.

Sharding (for cluster runs): --shard i --shards n processes selected frames
i, i+n, i+2n, ... into a shared output folder and writes restoration.shard{i}.json.
Afterwards, `--merge OUTPUT` checks every selected frame is present exactly once
and writes the same restoration.json an unsharded run would.
"""

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import bm3d
import cv2
import numpy as np

from check_recording import read_csv

if not hasattr(np, "trapz"):   # bm4d 4.x calls np.trapz on its coloured-PSD path; NumPy 2.4 removed it
    np.trapz = np.trapezoid

METHOD = "BM3D (bm3d_rgb, sRGB domain, Gaussian noise assumption)"
METHOD_GAT = ("BM3D-GAT (inverse sRGB, per-channel generalized Anscombe from calibrated Poisson-Gaussian fit, "
              "bm3d_rgb at sigma 1, closed-form exact unbiased inverse, sRGB)")
METHOD_GAT_PSD = ("BM3D-GAT-PSD (inverse sRGB, per-channel generalized Anscombe from calibrated Poisson-Gaussian fit, "
                  "opponent-space BM3D with the calibrated stabilized-domain noise cross-spectra, closed-form exact "
                  "unbiased inverse, sRGB)")
NOISE_MODEL = ("per-frame std of luminance residual after sigma=1.5 Gaussian blur, median over the "
               "flattest 20% of 8x8 blocks, divided by 0.63; uncalibrated")
PACKAGES = ("bm3d", "bm4d", "opencv-python", "opencv-python-headless", "numpy", "scipy", "PyWavelets")


def estimate_sigma(rgb, block=8):
    """Median residual std in the flattest 20% of 8x8 luminance blocks, in [0, 1] units.

    The finest Haar band is unusable on H.264 phone video: quantization zeroes it,
    so a MAD estimate there returns 0. This uses the residual after a sigma=1.5
    Gaussian blur, restricted to low-gradient blocks.
    """
    y = rgb @ np.array([0.299, 0.587, 0.114])
    smooth = cv2.GaussianBlur(y, (0, 0), 1.5)
    gradient = np.abs(cv2.Sobel(smooth, cv2.CV_64F, 1, 0)) + np.abs(cv2.Sobel(smooth, cv2.CV_64F, 0, 1))
    h, w = (np.array(y.shape) // block) * block
    tiles = lambda a: a[:h, :w].reshape(h // block, block, w // block, block)
    spread = tiles(y - smooth).std(axis=(1, 3)).ravel()
    flatness = tiles(gradient).mean(axis=(1, 3)).ravel()
    # 0.63 = measured response to added white Gaussian noise of 2, 5 and 10/255 on a pilot frame.
    return float(np.median(spread[flatness < np.percentile(flatness, 20)]) / 0.63)


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def gat(z, alpha, sigma2):
    """Generalized Anscombe transform: unit-variance output for var(z) = alpha * E[z] + sigma2."""
    return 2.0 / alpha * np.sqrt(np.maximum(alpha * z + 0.375 * alpha ** 2 + sigma2, 0.0))


def inverse_gat(d, alpha, sigma2):
    """Closed-form approximation of the exact unbiased inverse (Makitalo & Foi, IEEE TIP 2013)."""
    sigma = np.sqrt(max(sigma2, 0.0)) / alpha  # noise std in Poisson-normalized units
    d = np.maximum(d, 1e-6)
    s32 = np.sqrt(1.5)
    exact = 0.25 * d ** 2 + 0.25 * s32 / d - 1.375 / d ** 2 + 0.625 * s32 / d ** 3 - 0.125 - sigma ** 2
    return alpha * np.maximum(exact, 0.0)


def load_calibration(path):
    report = json.loads(Path(path).read_text())
    if report.get("domain") != "linear_inverse_srgb_0_1":
        raise ValueError(f"Unsupported calibration domain {report.get('domain')}")
    if not report.get("conditions"):
        raise ValueError("Calibration has no conditions")
    report["_dir"] = str(Path(path).resolve().parent)
    return report


def load_psd(report, condition, use_spatial):
    """Stabilized-domain 3x3 noise cross-spectra (TxT tiles) for a condition, and a record of what was used."""
    name = condition.get("files", {}).get("nps_flat_npz")
    if not name:
        raise ValueError("Calibration condition has no nps_flat_npz; use --psd white or recalibrate")
    path = Path(report["_dir"]) / name
    data = np.load(path)
    if use_spatial and "psd_total_cross" in data:
        array = "psd_total_cross"
    elif "psd_cross" in data:
        array = "psd_cross"
    else:   # older calibration: per-channel PSD only, cross terms unknown (treated as zero)
        array = "psd"
    cross = data[array] if array != "psd" else np.einsum("iyx,ij->ijyx", data["psd"], np.eye(3))
    tile = cross.shape[-1]
    nodc = np.ones((tile, tile), bool)
    nodc[0, 0] = False
    record = {"psd_file": str(path), "psd_array": array, "psd_tile": int(tile),
              "psd_stabilized_variance": [float(cross[i, i][nodc].mean()) for i in range(3)],
              "psd_scale": "stabilized units (white unit noise = 1) x frame pixels (bm3d convention), "
                           "then / (opponent channel range)^2 as in bm3d_rgb"}
    return cross, record


def opponent_psd(cross, shape, a):
    """Per-opponent-channel PSD at frame size from TxT RGB cross-spectra (before bm3d_rgb's range scaling).

    P_k = a_k S a_k^T at tile level, converted to an autocorrelation, Bartlett-tapered over |lag| < T/2
    (non-negative spectrum kept), embedded at frame size and transformed back; white unit noise in every
    channel gives M*N*sum(a_k^2), identical to bm3d_rgb's white scaling.
    """
    T = cross.shape[-1]
    M, N = shape
    lags = np.rint(np.fft.fftfreq(T) * T).astype(int)
    w = np.maximum(0.0, 1.0 - np.abs(lags) / (T / 2))
    taper = np.outer(w, w)
    opp = np.einsum("ki,ijyx,kj->kyx", a, cross, a)
    out = np.empty((M, N, 3))
    for k in range(3):
        acf = np.real(np.fft.ifft2(opp[k])) * taper
        kernel = np.zeros((M, N))
        kernel[np.ix_(lags % M, lags % N)] = acf
        psd = np.real(np.fft.fft2(kernel)) * M * N
        out[..., k] = np.maximum(psd, 1e-6 * psd.mean())
    return out


def lookup(calibration, iso, exposure_ms):
    """Nearest calibrated condition in log ISO and log exposure; returns (key, condition, exact)."""
    def distance(c):
        return abs(np.log2(c["iso"] / iso)) + abs(np.log2(c["exposure_ms"] / exposure_ms))
    key = min(calibration["conditions"], key=lambda k: distance(calibration["conditions"][k]))
    condition = calibration["conditions"][key]
    return key, condition, bool(distance(condition) < 0.05)


def denoise_gat(rgb, condition, black_subtracted, use_spatial=False, cross=None, psd_cache=None):
    lin = srgb_to_linear(rgb)
    out = np.empty_like(lin)
    stab = np.empty_like(lin)
    params = []
    alpha_key, sigma2_key = ("alpha_spatial", "sigma2_spatial") if use_spatial else ("alpha", "sigma2")
    for c in range(3):
        alpha, sigma2 = float(condition[alpha_key][c]), float(condition[sigma2_key][c])
        if alpha <= 0:
            raise ValueError(f"Calibration {alpha_key} must be positive, got {alpha}")
        black = float(condition["black_level"][c]) if black_subtracted else 0.0
        stab[..., c] = gat(lin[..., c] - black, alpha, sigma2)
        params.append((alpha, sigma2, black))
    if cross is None:
        den = bm3d.bm3d_rgb(stab, sigma_psd=1.0)
    else:
        z, imax, imin, _, a = bm3d.rgb_to(stab, "opp")
        key = (id(cross), stab.shape[:2])
        if psd_cache is None or key not in psd_cache:
            psd = opponent_psd(cross, stab.shape[:2], a)
            if psd_cache is not None:
                psd_cache[key] = psd
        else:
            psd = psd_cache[key]
        y = bm3d.bm3d(z, psd / ((imax - imin) ** 2)[None, None, :], "np")
        den = bm3d.rgb_to(y, "opp", True, imax, imin)[0]
    for c, (alpha, sigma2, black) in enumerate(params):
        out[..., c] = inverse_gat(den[..., c], alpha, sigma2) + black
    return linear_to_srgb(out)


def frames(source, colmap, wanted, input_dir):
    """Yield (frame_index, name, BGR uint8 full-resolution frame) for the wanted frames."""
    wanted = dict(wanted)
    if input_dir is not None:
        for index in sorted(wanted):
            name = wanted[index]
            frame = cv2.imread(str(input_dir / name), cv2.IMREAD_COLOR)
            original = cv2.imread(str(colmap / "images" / name))
            if frame is None or original is None:
                raise ValueError(f"Missing input or original image {name}")
            if original.shape[:2] != (frame.shape[0] // 2, frame.shape[1] // 2):
                raise ValueError(f"Input size does not match original variant for {name}")
            yield index, name, frame
        return
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    index = 0
    try:
        while wanted:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before frames {sorted(wanted)}")
            name = wanted.pop(index, None)
            index += 1
            if name is None:
                continue
            # Check the decode matches the frame the original variant used.
            original = cv2.imread(str(colmap / "images" / name))
            resized = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if original is None or not np.array_equal(original, resized):
                raise ValueError(f"Decoded frame does not match original variant for {name}")
            yield index - 1, name, frame
    finally:
        capture.release()


def _summary(source, sigma_scale, records, calibration=None, input_dir=None, psd_mode=None, noise_fit=None):
    return {
        "method": (METHOD_GAT_PSD if psd_mode == "calibrated" else METHOD_GAT) if calibration else METHOD,
        "psd_mode": psd_mode if calibration else None, "noise_fit_mode": noise_fit if calibration else None,
        "noise_model": f"calibrated Poisson-Gaussian, {calibration}" if calibration else NOISE_MODEL,
        "calibration": str(calibration) if calibration else None,
        "input_dir": str(input_dir) if input_dir else None,
        "sigma_scale": sigma_scale, "resolution": "denoised at capture resolution, saved full/ and 0.5x INTER_AREA images/",
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES if _installed(p)},
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "source": str(source), "frames": records,
        "total_seconds": float(sum(r["seconds"] for r in records)),
    }


def restore(source, colmap, output, limit, sigma_scale, shard=0, shards=1, calibration=None, input_dir=None,
            psd_mode="calibrated", noise_fit="auto"):
    report = load_calibration(calibration) if calibration else None
    psds, psd_cache = {}, {}
    black_subtracted = bool(report) and report.get("mu_reference") == "black_subtracted"
    meta = read_csv(source / "wide_info.csv")
    meta_row = {int(i): k for k, i in enumerate(meta["frame_index"])}
    selected = json.loads((colmap / "selected_frames.json").read_text())
    if limit:
        selected = selected[:limit]
    selected = selected[shard::shards]
    wanted = {item["frame_index"]: item["image"] for item in selected}
    sharded = shards > 1
    output.mkdir(parents=True, exist_ok=sharded)
    (output / "full").mkdir(exist_ok=sharded)
    (output / "images").mkdir(exist_ok=sharded)
    record_path = output / (f"restoration.shard{shard}.json" if sharded else "restoration.json")
    if record_path.exists():
        raise FileExistsError(record_path)
    records = []
    for frame_index, name, frame in frames(source, colmap, wanted, input_dir):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float64) / 255
        sigma = estimate_sigma(rgb)
        row = meta_row[frame_index]
        iso, exposure_ms = float(meta["iso"][row]), float(meta["exposure_sec"][row]) * 1000
        extra = {"iso": iso, "exposure_ms": exposure_ms}
        started = time.perf_counter()
        if report:
            key, condition, exact = lookup(report, iso, exposure_ms)
            use_spatial = noise_fit == "auto" and "alpha_spatial" in condition
            cross = None
            if psd_mode == "calibrated":
                if (key, use_spatial) not in psds:
                    psds[(key, use_spatial)] = load_psd(report, condition, use_spatial)
                cross, psd_record = psds[(key, use_spatial)]
                extra.update(psd_record)
            denoised = denoise_gat(rgb, condition, black_subtracted, use_spatial, cross, psd_cache)
            extra.update(calibration_condition=key, calibration_exact=exact,
                         noise_fit="spatial" if use_spatial else "temporal")
        else:
            denoised = bm3d.bm3d_rgb(rgb, sigma_psd=sigma * sigma_scale)
        seconds = time.perf_counter() - started
        out = cv2.cvtColor((np.clip(denoised, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output / "full" / name), out)
        cv2.imwrite(str(output / "images" / name), cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        residual = (rgb - np.clip(denoised, 0, 1)) * 255
        records.append({"image": name, "frame_index": frame_index, "sigma_est_8bit": sigma * 255,
                        "sigma_used_8bit": None if report else sigma * sigma_scale * 255,
                        "residual_rms_8bit": float(np.sqrt(np.mean(residual ** 2))), "seconds": seconds, **extra})
        print(f"{name} sigma={sigma * 255:.2f}/255 residual_rms={records[-1]['residual_rms_8bit']:.2f} {seconds:.1f}s", flush=True)
    summary = _summary(source, sigma_scale, records, calibration, input_dir, psd_mode, noise_fit)
    if sharded:
        summary.update(shard=shard, shards=shards)
    record_path.write_text(json.dumps(summary, indent=2) + "\n")


def merge(colmap, output, limit):
    """Combine restoration.shard*.json into restoration.json; fail on missing or duplicate frames."""
    selected = json.loads((colmap / "selected_frames.json").read_text())
    if limit:
        selected = selected[:limit]
    parts = sorted(output.glob("restoration.shard*.json"))
    if not parts:
        raise FileNotFoundError(f"No shard records in {output}")
    loaded = [json.loads(p.read_text()) for p in parts]
    shards = {part["shards"] for part in loaded}
    if len(shards) != 1 or len(loaded) != shards.pop():
        raise ValueError(f"Expected one record per shard, found {[p.name for p in parts]}")
    for key in ("source", "sigma_scale", "versions", "method", "calibration", "input_dir", "psd_mode", "noise_fit_mode"):
        if len({json.dumps(part.get(key), sort_keys=True) for part in loaded}) != 1:
            raise ValueError(f"Shards disagree on {key}")
    records = sorted((r for part in loaded for r in part["frames"]), key=lambda r: r["frame_index"])
    expected = [item["image"] for item in selected]
    if [r["image"] for r in records] != expected:
        raise ValueError("Shard frames do not match selected_frames.json exactly once each")
    for sub in ("full", "images"):
        missing = [n for n in expected if not (output / sub / n).exists()]
        if missing:
            raise FileNotFoundError(f"{sub}/ is missing {missing[:5]}")
    summary = _summary(loaded[0]["source"], loaded[0]["sigma_scale"], records, loaded[0]["calibration"], loaded[0]["input_dir"],
                       loaded[0].get("psd_mode"), loaded[0].get("noise_fit_mode"))
    summary["versions"] = loaded[0]["versions"]
    summary["host"] = loaded[0]["host"]
    summary["sharded"] = {"shards": len(loaded), "wall_seconds_max_shard": max(p["total_seconds"] for p in loaded)}
    (output / "restoration.json").write_text(json.dumps(summary, indent=2) + "\n")
    for p in parts:
        p.unlink()
    print(f"merged {len(records)} frames from {len(loaded)} shards into {output / 'restoration.json'}")


def _installed(name):
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Sensor Recorder session folder with wide.mp4 (ignored with --merge)")
    parser.add_argument("colmap", type=Path, help="original variant folder with images/ and selected_frames.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sigma-scale", type=float, default=1.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true", help="combine shard records already in OUTPUT")
    parser.add_argument("--calibration", type=Path, help="calibration.json from pilot/calibrate_noise.py (GAT mode)")
    parser.add_argument("--input-dir", type=Path, help="full-resolution PNGs from another restorer (cascade input)")
    parser.add_argument("--psd", choices=["calibrated", "white"], default="calibrated",
                        help="GAT mode: coloured noise cross-spectra from the calibration npz, or white unit sigma")
    parser.add_argument("--noise-fit", choices=["auto", "temporal"], default="auto",
                        help="GAT mode: per-frame (alpha_spatial) fit when the calibration has it, or the temporal fit")
    args = parser.parse_args()
    if args.merge:
        merge(args.colmap, args.output, args.limit)
    else:
        if not 0 <= args.shard < args.shards:
            parser.error("--shard must be in [0, --shards)")
        restore(args.source, args.colmap, args.output, args.limit, args.sigma_scale, args.shard, args.shards,
                args.calibration, args.input_dir, args.psd, args.noise_fit)
