"""Collect pilot variant results into one table and slide figures.

Each --entry is label=run_dir, where run_dir holds eval/board_flatness.json and
eval/board_error_map.png, and optionally colmap/reconstruction.json and
metric/scale.json (end-to-end pose runs). Fixed-pose runs inherit the original
model's registration and scale; pass --fixed-pose-from for those values.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_recording import read_csv


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def row(label, run, fallback):
    board = load(run / "eval" / "board_flatness.json")
    recon = load(run / "colmap" / "reconstruction.json") or fallback["recon"]
    scale = load(run / "metric" / "scale.json") or fallback["scale"]
    model = max(recon["models"], key=lambda m: m["registered_frames"]) if recon and recon["models"] else None
    attempted = recon.get("attempted_frames", recon.get("selected_frames")) if recon else None
    return {
        "label": label, "run": str(run),
        "registered": f"{model['registered_frames']}/{attempted}" if model else "failed",
        "points3D": model["points3D"] if model else None,
        "reproj_px": model["mean_reprojection_error_px"] if model else None,
        "m_per_unit": scale["meters_per_original_sfm_unit"] if scale else None,
        "withheld_marker_mm": scale["withheld_marker_mean_edge_mm"] if scale else None,
        "board": board,
    }


def table(rows):
    head = ("| Variant | Registered | Points | Reproj (px) | Withheld marker (mm) | Board RMS (mm) | Median abs (mm) "
            "| ≤1 / ≤2 mm | Signed mean (mm) | Coverage | Corner→mesh mean (mm) |\n|" + "---|" * 11)
    lines = [head]
    for r in rows:
        b = r["board"]
        lines.append(
            f"| {r['label']} | {r['registered']} | {r['points3D']:,} | {r['reproj_px']:.3f} | {r['withheld_marker_mm']:.2f} "
            f"| {b['rms_mm']:.2f} | {b['median_abs_mm']:.2f} | {b['fraction_within_mm']['1']:.1%} / {b['fraction_within_mm']['2']:.1%} "
            f"| {b['signed_mean_mm']:+.2f} | {b['coverage_fraction_2mm_cells']:.0%} | {b['corner_to_mesh_mm']['mean']:.2f} |")
    return "\n".join(lines)


def maps(rows, out):
    images = [Image.open(Path(r["run"]) / "eval" / "board_error_map.png").convert("RGB") for r in rows]
    h = max(i.height for i in images)
    sheet = Image.new("RGB", (sum(i.width for i in images), h + 40), "white")
    draw, x = ImageDraw.Draw(sheet), 0
    font = ImageFont.load_default(size=26)
    for r, i in zip(rows, images):
        sheet.paste(i, (x, 40))
        draw.text((x + 20, 6), r["label"], fill="black", font=font)
        x += i.width
    sheet.save(out)


def crops(session, selected, restored_full, out, regions, frame=None):
    frames = read_csv(session / "wide_info.csv")
    gyro = read_csv(session / "gyroscope.csv")
    speed = np.linalg.norm(np.column_stack([gyro[k] for k in ("gx_rad_s", "gy_rad_s", "gz_rad_s")]), axis=1)
    picks = json.loads(selected.read_text())
    at = {p["frame_index"]: float(np.interp(frames["sensor_sec"][p["frame_index"]], gyro["sensor_sec"], speed)) for p in picks}
    index = frame if frame is not None else max(at, key=at.get)
    name = f"frame_{index:06d}.png"
    capture = cv2.VideoCapture(str(session / "wide.mp4"))
    for _ in range(index + 1):
        ok, original = capture.read()
    capture.release()
    restored = cv2.imread(str(restored_full / name))
    tiles = []
    for y, x, size in regions:
        a = original[y:y + size, x:x + size]
        b = restored[y:y + size, x:x + size]
        pair = np.hstack([a, np.full((size, 6, 3), 255, np.uint8), b])
        tiles.append(cv2.resize(pair, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    width = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 8), (0, width - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    body = np.vstack(tiles)
    captions = [f"{name}: left original, right NAFNet-REDS (2x zoom)",
                f"exposure {frames['exposure_sec'][index] * 1000:.2f} ms, ISO {frames['iso'][index]:.0f}, gyro {at[index]:.2f} rad/s"]
    header = np.full((76, body.shape[1], 3), 255, np.uint8)
    for line, text in enumerate(captions):
        cv2.putText(header, text, (10, 30 + 34 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([header, body]))
    return {"frame": name, "gyro_rad_s": at[index], "exposure_ms": float(frames["exposure_sec"][index] * 1000),
            "iso": float(frames["iso"][index]), "regions_yx_size": regions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", required=True, help="label=run_dir")
    parser.add_argument("--fixed-pose-from", type=Path, required=True,
                        help="original run dir with colmap/reconstruction.json and metric/scale.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--restored-full", type=Path)
    parser.add_argument("--crop", action="append", default=[], help="y,x,size in full-resolution pixels")
    parser.add_argument("--crop-frame", type=int)
    args = parser.parse_args()
    fallback = {"recon": load(args.fixed_pose_from / "colmap" / "reconstruction.json"),
                "scale": load(args.fixed_pose_from / "metric" / "scale.json")}
    rows = [row(label, Path(run), fallback) for label, run in (e.split("=", 1) for e in args.entry)]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.md").write_text(table(rows) + "\n")
    (args.output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    maps(rows, args.output / "board_error_maps.png")
    if args.session and args.restored_full and args.crop:
        info = crops(args.session, args.fixed_pose_from / "colmap" / "selected_frames.json", args.restored_full,
                     args.output / "restoration_crops.png", [tuple(map(int, c.split(","))) for c in args.crop],
                     args.crop_frame)
        (args.output / "restoration_crops.json").write_text(json.dumps(info, indent=2) + "\n")
    print(table(rows))
