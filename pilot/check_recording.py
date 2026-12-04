"""Inspect Sensor Recorder exports without changing the source session."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHEET_COLUMNS = 4


def read_csv(path):
    with path.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    columns = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        try:
            columns[name] = np.array([float(v) for v in values])
        except ValueError:  # text columns such as exposure_source (Sensor Recorder 1.6)
            columns[name] = np.array(values)
    return columns


def describe(values):
    return {"min": float(np.min(values)), "median": float(np.median(values)),
            "max": float(np.max(values))}


def frame_runs(mask, times, max_gap=5):
    """Group flagged frames into runs, bridging gaps of up to max_gap unflagged frames."""
    index = np.flatnonzero(mask)
    if index.size == 0:
        return []
    groups = np.split(index, np.flatnonzero(np.diff(index) > max_gap + 1) + 1)
    return [{"first_frame": int(g[0]), "last_frame": int(g[-1]), "start_sec": round(float(times[g[0]]), 3),
             "end_sec": round(float(times[g[-1]]), 3), "flagged_frames": int(g.size)} for g in groups]


def inspect(source, output, defocus_ratio=0.5, defocus_max_blur_px=2.0, clip_level=250, clip_fraction=0.10):
    output.mkdir(parents=True, exist_ok=True)
    frames = read_csv(source / "wide_info.csv")
    gyro = read_csv(source / "gyroscope.csv")
    meta = json.loads((source / "meta.json").read_text())
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
        str(source / "wide.mp4")]))
    pts = np.array([float(f["best_effort_timestamp_time"]) for f in probe["frames"]])
    origin = frames["sensor_sec"][0]
    camera_time = frames["sensor_sec"] - origin
    gyro_time = gyro["sensor_sec"] - origin
    camera_dt = np.diff(camera_time)
    gyro_dt = np.diff(gyro_time)
    if np.any(camera_dt <= 0) or np.any(gyro_dt <= 0):
        raise ValueError("Sensor timestamps must increase strictly for this analysis")
    rates = np.column_stack([gyro[k] for k in ("gx_rad_s", "gy_rad_s", "gz_rad_s")])
    speed = np.linalg.norm(rates, axis=1)
    # Per-frame rotational blur length in full-resolution pixels (see frame_quality.method in the report).
    if "exposure_mid_sensor_sec" in frames:
        exposure_mid = frames["exposure_mid_sensor_sec"]
    else:
        exposure_mid = frames["sensor_sec"] + frames["exposure_sec"] / 2
    pitch_yaw = np.hypot(np.interp(exposure_mid, gyro["sensor_sec"], gyro["gx_rad_s"]),
                         np.interp(exposure_mid, gyro["sensor_sec"], gyro["gy_rad_s"]))
    gyro_blur_px = pitch_yaw * frames["exposure_sec"] * frames["fx_px"]
    window = max(1, round(1 / np.median(gyro_dt)))
    rolling_rms = np.sqrt(np.convolve(speed ** 2, np.ones(window) / window, mode="valid"))
    still_index = int(np.argmin(rolling_rms))
    report = {
        "source": str(source), "camera_rows": len(camera_time), "video_frames": len(pts),
        "camera_interval_ms": describe(camera_dt * 1000),
        "gyro_samples": len(gyro_time), "gyro_rate_hz": float(1 / np.median(gyro_dt)),
        "gyro_interval_ms": describe(gyro_dt * 1000),
        "gyro_gaps_over_1_5_nominal": int(np.sum(gyro_dt > 1.5 * np.median(gyro_dt))),
        "camera_gaps_over_1_5_nominal": int(np.sum(camera_dt > 1.5 * np.median(camera_dt))),
        "sensor_time_span_sec": [float(camera_time[0]), float(camera_time[-1])],
        "gyro_time_span_sec": [float(gyro_time[0]), float(gyro_time[-1])],
        "exposure_ms": describe(frames["exposure_sec"] * 1000),
        "iso": describe(frames["iso"]), "fx_px": describe(frames["fx_px"]),
        "width_px": sorted(set(frames["width_px"].astype(int).tolist())),
        "height_px": sorted(set(frames["height_px"].astype(int).tolist())),
        "requested_resolution": meta["recording_settings"]["wide"]["resolution"],
        "angular_speed_rad_s": describe(speed),
        "lowest_rotation_one_second_window": {
            "start_sec": float(gyro_time[still_index]),
            "end_sec": float(gyro_time[still_index + window - 1]),
            "rms_rad_s": float(rolling_rms[still_index]),
        },
        "method": "Video optical-flow magnitude includes translation and rotation. Shared clock and gross event agreement do not establish sub-frame synchronization or camera-to-IMU calibration.",
    }
    if len(pts) != len(camera_time):
        raise ValueError("Video/metadata count mismatch; frame correspondence needs investigation")
    report["max_relative_pts_error_ms"] = float(np.max(np.abs((pts - pts[0]) - camera_time)) * 1000)
    report["record_slot_gaps"] = int(np.sum(np.diff(frames["record_slot"]) != 1))
    chosen = set(np.argmin(abs(camera_time - t)) for t in np.arange(0, camera_time[-1], 2))
    sheet_rows = -(-len(chosen) // SHEET_COLUMNS)
    sheet = Image.new("RGB", (SHEET_COLUMNS * 480, sheet_rows * 300), "white")
    drawer = ImageDraw.Draw(sheet)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    detections = []
    flow_time, flow_speed, flow_inlier_ratio = [], [], []
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    previous = None
    count, tile = 0, 0
    sharpness, clipped_fraction = [], []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if count >= len(camera_time):
            raise ValueError("Decoder produced extra frames")
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clipped_fraction.append(float(np.mean(full_gray >= clip_level)))
        # Half resolution keeps sensor noise from dominating the Laplacian at high ISO.
        half = cv2.resize(full_gray, (full_gray.shape[1] // 2, full_gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sharpness.append(float(cv2.Laplacian(half, cv2.CV_64F).var()))
        gray = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)
        if previous is not None:
            points = cv2.goodFeaturesToTrack(previous, 250, 0.015, 9)
            if points is not None and len(points) >= 10:
                following, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
                old = points[status.ravel() == 1].reshape(-1, 2)
                new = following[status.ravel() == 1].reshape(-1, 2)
                if len(old) >= 10:
                    _, mask = cv2.findHomography(old, new, cv2.RANSAC, 2.0)
                    if mask is not None and np.sum(mask) >= 10:
                        valid = mask.ravel().astype(bool)
                        movement = np.median(np.linalg.norm(new[valid] - old[valid], axis=1))
                        flow_time.append((camera_time[count] + camera_time[count - 1]) / 2)
                        flow_speed.append(float(movement / camera_dt[count - 1]))
                        flow_inlier_ratio.append(float(np.mean(valid)))
        previous = gray
        if count in chosen:
            _, ids, _ = detector.detectMarkers(frame)
            found = [] if ids is None else ids.ravel().tolist()
            detections.append({"time_sec": float(camera_time[count]), "ids": found})
            x, y = (tile % SHEET_COLUMNS) * 480, (tile // SHEET_COLUMNS) * 300
            thumb = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2RGB))
            sheet.paste(thumb, (x, y + 25))
            drawer.text((x + 8, y + 6), f"{camera_time[count]:.1f} s | frame {count}", fill="black")
            tile += 1
        count += 1
    capture.release()
    if count != len(camera_time):
        raise ValueError(f"Decoded {count} frames for {len(camera_time)} metadata rows")
    sharpness, clipped_fraction = np.array(sharpness), np.array(clipped_fraction)
    soft = sharpness < defocus_ratio * np.median(sharpness)
    defocus_suspect = soft & (gyro_blur_px <= defocus_max_blur_px)
    soft_motion = soft & ~defocus_suspect
    clipped = clipped_fraction > clip_fraction
    per_frame = {"sharpness_lapvar": sharpness, "gyro_blur_px": gyro_blur_px, "clipped_fraction": clipped_fraction,
                 "defocus_suspect": defocus_suspect, "soft_motion": soft_motion, "clipped": clipped}
    with (output / "frames.jsonl").open("w") as manifest:
        for index in range(count):
            row = {name: values[index].item() for name, values in frames.items()}
            row.update({name: values[index].item() for name, values in per_frame.items()})
            manifest.write(json.dumps(row) + "\n")
    report["frame_quality"] = {
        "thresholds": {"defocus_ratio_of_median_sharpness": defocus_ratio, "defocus_max_gyro_blur_px": defocus_max_blur_px,
                       "clip_level": clip_level, "clipped_frame_fraction": clip_fraction},
        "sharpness_lapvar_half_res": describe(sharpness),
        "gyro_blur_px": {**describe(gyro_blur_px), "p90": float(np.percentile(gyro_blur_px, 90))},
        "clipped_fraction": describe(clipped_fraction),
        "soft_frames": int(soft.sum()), "defocus_suspect_frames": int(defocus_suspect.sum()),
        "soft_motion_frames": int(soft_motion.sum()), "clipped_frames": int(clipped.sum()),
        "defocus_suspect_runs": frame_runs(defocus_suspect, camera_time),
        "soft_motion_runs": frame_runs(soft_motion, camera_time),
        "method": ("Sharpness is Laplacian variance at half resolution, judged against this clip's median, so it flags "
                   "frames softer than the rest of the clip, not an absolute focus score, and it is not comparable "
                   "across clips with different noise. gyro_blur_px uses pitch/yaw rate at the exposure midpoint times "
                   "exposure times fx; roll and translation are ignored, so it is a lower bound on motion blur. A soft "
                   "frame with low gyro blur is a defocus suspect, not a confirmed defocus."),
    }
    report["decoded_frames"] = count
    report["sampled_marker_detections"] = detections
    report["optical_flow_pairs"] = len(flow_time)
    sheet.save(output / "contact-sheet.jpg", quality=92)
    fig, axes = plt.subplots(7, 1, figsize=(12, 16), sharex=True, constrained_layout=True)
    for axis, label in enumerate(("gyro x", "gyro y", "gyro z")):
        axes[0].plot(gyro_time, rates[:, axis], linewidth=0.8, label=label)
    axes[0].set_ylabel("Angular rate (rad/s)")
    axes[0].legend(ncol=3, loc="upper left")
    axes[1].plot(flow_time, flow_speed, color="tab:blue", linewidth=1)
    axes[1].set_ylabel("Median image motion\n(px/s at 640 × 360)")
    axes[2].plot(camera_time, sharpness, color="tab:blue", linewidth=0.8)
    axes[2].axhline(defocus_ratio * np.median(sharpness), color="0.4", linestyle="--", linewidth=0.8,
                    label=f"{defocus_ratio:g} × median")
    axes[2].scatter(camera_time[defocus_suspect], sharpness[defocus_suspect], s=6, color="tab:red", zorder=3,
                    label=f"defocus suspect ({int(defocus_suspect.sum())})")
    axes[2].scatter(camera_time[soft_motion], sharpness[soft_motion], s=6, color="tab:orange", zorder=3,
                    label=f"soft, gyro blur > {defocus_max_blur_px:g} px ({int(soft_motion.sum())})")
    axes[2].set_ylabel("Sharpness\n(Laplacian var, ½ res)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[3].plot(camera_time, gyro_blur_px, color="tab:blue", linewidth=0.8)
    axes[3].axhline(defocus_max_blur_px, color="0.4", linestyle="--", linewidth=0.8)
    axes[3].set_ylabel("Gyro blur estimate\n(px, pitch/yaw only)")
    axes[4].plot(camera_time, clipped_fraction * 100, color="tab:blue", linewidth=0.8)
    axes[4].axhline(clip_fraction * 100, color="0.4", linestyle="--", linewidth=0.8)
    axes[4].set_ylabel(f"Pixels ≥ {clip_level}\n(% of frame)")
    axes[5].plot(camera_time, frames["exposure_sec"] * 1000, color="tab:blue")
    axes[5].set_ylabel("Exposure (ms)")
    axes[6].plot(camera_time, frames["iso"], color="tab:blue")
    axes[6].set_ylabel("ISO")
    axes[6].set_xlabel("Seconds from first camera timestamp")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(f"Phone recording quality check · {source.name}\nOptical motion includes camera translation; no time offset fitted", fontsize=12)
    fig.savefig(output / "motion-and-exposure.png", dpi=150)
    plt.close(fig)
    (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--defocus-ratio", type=float, default=0.5,
                        help="soft = sharpness below this fraction of the clip median (default 0.5)")
    parser.add_argument("--defocus-max-blur-px", type=float, default=2.0,
                        help="soft frames with gyro blur at or below this are defocus suspects (default 2 px)")
    parser.add_argument("--clip-level", type=int, default=250, help="luma counted as clipped (default 250)")
    parser.add_argument("--clip-fraction", type=float, default=0.10,
                        help="frame flagged clipped above this fraction of clipped pixels (default 0.10)")
    args = parser.parse_args()
    inspect(args.source.resolve(), args.output.resolve(), args.defocus_ratio, args.defocus_max_blur_px,
            args.clip_level, args.clip_fraction)
