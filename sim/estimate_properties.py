"""Estimate each segmented object's physical properties with a vision-language model (Claude).

For every object in <assets>/objects.json: project its 3D box into the available full-resolution frames (COLMAP
poses), keep the frame where it is largest and fully in view, save a crop, and send the crop plus the measured
geometry (height, footprint, solid volume) to Claude. The reply is validated against a schema (mass, friction,
restitution, material, hollow or not, colour) and written to <assets>/properties.json, with the crop paths and the
prompt so the estimate can be audited.

  .venv/bin/python sim/estimate_properties.py <assets> <frames_dir> <metric_sparse_model> [--crops-only]

--crops-only writes the crops and prompts without calling the API (no credentials needed). Credentials: the SDK
reads ANTHROPIC_API_KEY (or an `ant auth login` profile).
Frames: files named <anything>frame_NNNNNN.png whose frame_NNNNNN.png is an image of the sparse model.
"""
import argparse
import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"


class PhysicalProperties(BaseModel):
    identification: str = Field(description="What the object most likely is, e.g. 'unopened 5 oz tuna can'")
    material: str = Field(description="Dominant material of the outer surface that a gripper would touch")
    hollow_or_mostly_empty: bool
    mass_g: float = Field(description="Best estimate of total mass in grams")
    mass_g_low: float
    mass_g_high: float
    friction_vs_rubber: float = Field(description="Static friction coefficient of its outer surface against a dry "
                                                  "rubber gripper pad")
    friction_vs_table: float = Field(description="Static friction coefficient against a paper-covered wooden table")
    restitution: float = Field(description="Coefficient of restitution when dropped on a table, 0 to 1")
    rgb: list[float] = Field(description="Dominant colour as three floats in 0..1")
    reasoning: str = Field(description="Two or three sentences: the cues and the arithmetic behind mass and friction")


SYSTEM = ("You estimate physical properties of real household objects for a physics simulator. You get one photo "
          "crop of the object, taken with a phone, and its size as measured from a metric 3D reconstruction (which "
          "can be off by a few millimetres and may miss glossy surfaces). Use what the object appears to be, typical "
          "product specifications you know, and the measured size. Prefer the mass of the actual product over "
          "density times volume when you recognise it; the reconstructed volume treats the object as solid down to "
          "the table. Give calibrated ranges rather than false precision.")


def frames_by_name(frames_dir, pattern):
    out = {}
    for p in sorted(Path(frames_dir).glob(pattern)):
        m = re.search(r"(frame_\d{6})\.png$", p.name)
        if m:
            out[m.group(1) + ".png"] = p
    return out


def project(rec, image, pts_world, full_size):
    cam = rec.cameras[image.camera_id]
    K = cam.calibration_matrix() * np.array([[full_size[0] / cam.width], [full_size[1] / cam.height], [1.0]])
    T = image.cam_from_world().matrix()
    pc = pts_world @ T[:, :3].T + T[:, 3]
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def best_crop(obj, frame_tf, rec, frames, margin=0.3):
    lo, hi = np.array(obj["aabb_m"][0]), np.array(obj["aabb_m"][1])
    lo[2] = 0.0
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    world = corners @ frame_tf["R"] + frame_tf["origin"]
    by_name = {im.name: im for im in rec.images.values()}
    best = None
    for name, path in frames.items():
        if name not in by_name:
            continue
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        uv, z = project(rec, by_name[name], world, (w, h))
        if (z <= 0).any():
            continue
        x0, y0 = uv.min(axis=0)
        x1, y1 = uv.max(axis=0)
        inside = x0 >= 0 and y0 >= 0 and x1 < w and y1 < h
        area = (x1 - x0) * (y1 - y0)
        if inside and (best is None or area > best[0]):
            mx, my = margin * (x1 - x0), margin * (y1 - y0)
            box = [int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my))]
            best = (area, name, img[box[1]:box[3], box[0]:box[2]], box)
    return best


def prompt_for(obj):
    widths = obj["cross_section_widths"]["50pct"] or []
    wmin = min(widths, key=lambda r: r["width_m"]) if widths else None
    wmax = max(widths, key=lambda r: r["width_m"]) if widths else None
    lines = [f"Measured from the 3D reconstruction (object standing on a table):",
             f"- height above the table: {obj['height_m'] * 1000:.1f} mm",
             f"- footprint area: {obj['footprint_area_mm2']:.0f} mm^2",
             f"- solid volume if filled down to the table: {obj['solid_volume_cm3']:.1f} cm^3"]
    if wmin:
        lines.append(f"- horizontal width at half height: {wmin['width_m'] * 1000:.1f} mm (narrowest) to "
                     f"{wmax['width_m'] * 1000:.1f} mm (widest)")
    lines.append("The object is in the centre of the crop. Estimate its physical properties.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", type=Path)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--glob", default="*.png", help="frames of THIS pass only (same frame number = different pose "
                                                     "in another pass), e.g. 'ref_*.png'")
    ap.add_argument("--crops-only", action="store_true")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    report = json.loads((args.assets / "objects.json").read_text())
    tf = {"origin": np.array(report["board_frame"]["origin_world_m"]),
          "R": np.array(report["board_frame"]["R_rows_u_v_n"])}
    # objects.json heights are above the fitted board plane; it sits within a fraction of a mm of the marker plane
    rec = pycolmap.Reconstruction(str(args.model))
    frames = frames_by_name(args.frames_dir, args.glob)
    if not frames:
        raise SystemExit(f"no frame_NNNNNN.png files in {args.frames_dir}")
    client = None
    if not args.crops_only:
        import anthropic
        client = anthropic.Anthropic()

    out = {"model": MODEL, "system": SYSTEM, "source": "api" if client else "crops-only", "objects": {}}
    for obj in report["objects"]:
        crop = best_crop(obj, tf, rec, frames)
        if crop is None:
            print(f"{obj['name']}: not fully visible in any frame; skipped")
            continue
        _, frame_name, img, box = crop
        crop_path = args.assets / obj["name"] / "crop.jpg"
        cv2.imwrite(str(crop_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        text = prompt_for(obj)
        entry = {"crop": str(crop_path.relative_to(args.assets)), "frame": frame_name, "crop_box_px": box,
                 "prompt": text}
        if client:
            data = base64.standard_b64encode(crop_path.read_bytes()).decode()
            response = client.beta.messages.parse(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                thinking={"type": "adaptive"},
                output_config={"effort": args.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                    {"type": "text", "text": text}]}],
                output_format=PhysicalProperties,
            )
            if response.stop_reason == "refusal" or response.parsed_output is None:
                print(f"{obj['name']}: no estimate (stop_reason {response.stop_reason})")
                entry["error"] = f"stop_reason {response.stop_reason}"
            else:
                entry["properties"] = response.parsed_output.model_dump()
                entry["served_by"] = response.model
                p = entry["properties"]
                print(f"{obj['name']:15s} {p['identification'][:40]:40s} {p['mass_g']:6.1f} g  "
                      f"mu_rubber {p['friction_vs_rubber']:.2f}  mu_table {p['friction_vs_table']:.2f}")
        else:
            print(f"{obj['name']}: crop from {frame_name} -> {crop_path}")
        out["objects"][obj["name"]] = entry
    target = args.assets / ("properties.json" if client else "properties_prompts.json")
    target.write_text(json.dumps(out, indent=1))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
