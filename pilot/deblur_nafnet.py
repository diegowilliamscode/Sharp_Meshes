"""Restore the COLMAP-selected frames with a pretrained NAFNet width-64 checkpoint.

Checkpoints: REDS or GoPro (deblurring) and SIDD (smartphone denoising). Each uses the block
configuration from its options/test/<dataset>/NAFNet-width64.yml.

Cascades: --input-dir reads full-resolution PNGs written by another restorer (its full/ folder),
named like the selected COLMAP images, instead of decoding wide.mp4. Those inputs are not
compared against the original variant (they are restored, not decoded), only checked for size.

Frames are decoded from wide.mp4 at capture resolution, restored as RGB in [0, 1], then
downsampled with the same INTER_AREA 0.5x resize as pilot/reconstruct_pilot.py,
so frame names and camera geometry match the original variant one-to-one.

Inference uses plain NAFNet on overlapping 384x384 tiles with linear feathering.
NAFNet was trained on 256x256 crops; the authors' TLC test-time wrapper pools
over windows 1.5x the training size, which 384 tiles reproduce while keeping
memory within an 8 GB M1.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

VENDOR = Path(__file__).resolve().parent / "vendor" / "NAFNet"
CHECKPOINTS = {
    "reds": ("NAFNet-REDS-width64.pth", "14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X"),
    "gopro": ("NAFNet-GoPro-width64.pth", "1S0PVRbyTakYY9a82kujgZLbMihfNBLfC"),
    "sidd": ("NAFNet-SIDD-width64.pth", "14Fht1QQJ2gMlk4N1ERCRuElg8JfjrWWR"),
}
# Block configuration per checkpoint (vendor/NAFNet/options/test/*/NAFNet-width64.yml).
ARCH = {
    "reds": dict(middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1]),
    "gopro": dict(middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1]),
    "sidd": dict(middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2]),
}
# A tile is flagged divergent when its raw (unclamped) output leaves this range.
DIVERGENT = (-0.5, 1.5)


def weights_path(checkpoint):
    return VENDOR / "experiments" / "pretrained_models" / CHECKPOINTS[checkpoint][0]


def load_arch():
    """Import NAFNet_arch without executing basicsr's package __init__ files."""
    archs = VENDOR / "basicsr" / "models" / "archs"
    for name, path in (("basicsr", VENDOR / "basicsr"), ("basicsr.models", VENDOR / "basicsr" / "models"),
                       ("basicsr.models.archs", archs)):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules.setdefault(name, module)
    utils = types.ModuleType("basicsr.utils")
    utils.get_root_logger = lambda *a, **k: logging.getLogger("basicsr")
    sys.modules.setdefault("basicsr.utils", utils)
    for short in ("arch_util", "local_arch", "NAFNet_arch"):
        name = f"basicsr.models.archs.{short}"
        spec = importlib.util.spec_from_file_location(name, archs / f"{short}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules["basicsr.models.archs.NAFNet_arch"].NAFNet


def build(device, checkpoint="reds"):
    NAFNet = load_arch()
    net = NAFNet(img_channel=3, width=64, **ARCH[checkpoint])
    state = torch.load(weights_path(checkpoint), map_location="cpu", weights_only=True)
    net.load_state_dict(state["params"] if "params" in state else state, strict=True)
    return net.eval().to(device)


def positions(length, tile, stride):
    starts = list(range(0, max(length - tile, 0) + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


@torch.no_grad()
def restore(net, rgb, device, tile=384, overlap=64, batch=4):
    """rgb: HxWx3 float32 in [0, 1]. Returns (restored HxWx3 in [0, 1], tile count, divergent tile boxes)."""
    h, w, _ = rgb.shape
    ramp = np.minimum(np.arange(tile) + 1, overlap) / overlap
    ramp = np.minimum(ramp, ramp[::-1])
    weight = np.outer(ramp, ramp).astype(np.float32)
    out = np.zeros_like(rgb)
    norm = np.zeros((h, w, 1), np.float32)
    boxes = [(y, x) for y in positions(h, tile, tile - overlap) for x in positions(w, tile, tile - overlap)]
    divergent = []
    for i in range(0, len(boxes), batch):
        chunk = boxes[i:i + batch]
        inp = np.stack([rgb[y:y + tile, x:x + tile] for y, x in chunk]).transpose(0, 3, 1, 2)
        raw = net(torch.from_numpy(np.ascontiguousarray(inp)).to(device)).float().cpu().numpy()
        for (y, x), r in zip(chunk, raw):
            if not np.isfinite(r).all() or r.min() < DIVERGENT[0] or r.max() > DIVERGENT[1]:
                divergent.append([int(y), int(x)])
        pred = np.clip(raw, 0, 1)
        for (y, x), p in zip(chunk, pred.transpose(0, 2, 3, 1)):
            out[y:y + tile, x:x + tile] += p * weight[..., None]
            norm[y:y + tile, x:x + tile] += weight[..., None]
    return out / norm, len(boxes), divergent


def selected_images(source, selected, decoded_frames):
    if decoded_frames is not None:
        for item in selected:
            name = item["image"]
            frame = cv2.imread(str(decoded_frames / name), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Missing decoded frame {name}")
            yield item["frame_index"], name, frame
        return

    wanted = {item["frame_index"]: item["image"] for item in selected}
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    try:
        index = 0
        while wanted:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before frames {sorted(wanted)}")
            if index in wanted:
                yield index, wanted.pop(index), frame
            index += 1
    finally:
        capture.release()


def main(source, colmap, output, limit, device_name, check, checkpoint, decoded_frames=None, input_dir=None):
    if decoded_frames is not None and input_dir is not None:
        raise ValueError("Use --decoded-frames or --input-dir, not both")
    device = torch.device(device_name)
    net = build(device, checkpoint)
    selected = json.loads((colmap / "selected_frames.json").read_text())
    if limit:
        selected = selected[:limit]
    if not selected:
        raise ValueError("No input frames selected")
    output.mkdir(parents=True, exist_ok=False)
    (output / "full").mkdir()
    (output / "images").mkdir()
    records = []
    for index, name, frame in selected_images(source, selected, decoded_frames or input_dir):
        height, width = frame.shape[:2]
        original = cv2.imread(str(colmap / "images" / name))
        if original is None:
            raise ValueError(f"Missing original variant image {name}")
        if input_dir is not None:
            if original.shape[:2] != (height // 2, width // 2):
                raise ValueError(f"Input frame size {width}x{height} does not match original variant for {name}")
        elif not np.array_equal(original, cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)):
            raise ValueError(f"Decoded frame does not match original variant for {name}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        started = time.perf_counter()
        restored, tiles, divergent = restore(net, rgb, device)
        seconds = time.perf_counter() - started
        record = {"image": name, "frame_index": index, "seconds": seconds,
                  "mean_abs_change_8bit": float(np.mean(np.abs(restored - rgb)) * 255),
                  "tiles": tiles, "divergent_tiles": divergent}
        if check:
            cpu = restore(build(torch.device("cpu"), checkpoint), rgb[:384, :384], torch.device("cpu"))[0]
            record["mps_vs_cpu_max_abs_8bit"] = float(np.max(np.abs(cpu - restore(net, rgb[:384, :384], device)[0])) * 255)
        out = cv2.cvtColor((restored * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output / "full" / name), out)
        cv2.imwrite(str(output / "images" / name), cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        records.append(record)
        print(json.dumps(record), flush=True)
    summary = {
        "method": f"{CHECKPOINTS[checkpoint][0][:-4]} (pretrained, frozen), plain NAFNet on 384x384 tiles, overlap 64, linear feathering",
        "weights": str(weights_path(checkpoint).relative_to(VENDOR.parent.parent.parent)),
        "weights_sha256": hashlib.sha256(weights_path(checkpoint).read_bytes()).hexdigest(),
        "weights_source": f"https://github.com/megvii-research/NAFNet README, gdrive id {CHECKPOINTS[checkpoint][1]}",
        "divergence_rule": f"tile flagged if raw output is non-finite or outside {DIVERGENT}; flagged tiles are still clamped and blended, not replaced",
        "divergent_tiles_total": sum(len(r["divergent_tiles"]) for r in records),
        "tiles_total": sum(r["tiles"] for r in records),
        "nafnet_commit": (VENDOR / ".git" / "HEAD").read_text().strip(),
        "device": device_name, "torch": torch.__version__,
        "input": f"sRGB video frame, RGB float in [0, 1], {width}x{height}",
        "decoded_frames": str(decoded_frames) if decoded_frames else None,
        "input_dir": str(input_dir) if input_dir else None,
        "input_restoration": _input_method(input_dir),
        "arch": ARCH[checkpoint],
        "resolution": f"restored at {width}x{height}, saved full/ and 0.5x INTER_AREA images/",
        "source": str(source), "frames": records,
        "total_seconds": float(sum(r["seconds"] for r in records)),
    }
    (output / "restoration.json").write_text(json.dumps(summary, indent=2) + "\n")


def _input_method(input_dir):
    """Method string of the restorer that produced a cascade input (its restoration.json beside full/)."""
    if input_dir is None:
        return None
    meta = Path(input_dir).parent / "restoration.json"
    return json.loads(meta.read_text()).get("method") if meta.exists() else "unknown"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Sensor Recorder session folder with wide.mp4")
    parser.add_argument("colmap", type=Path, help="original variant folder with images/ and selected_frames.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--check", action="store_true", help="compare MPS and CPU output on one tile per frame")
    parser.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), default="reds")
    parser.add_argument("--decoded-frames", type=Path, help="Lossless full-resolution PNGs from the original video decoder, named like the selected COLMAP images")
    parser.add_argument("--input-dir", type=Path, help="Full-resolution PNGs from another restorer (cascade input), named like the selected COLMAP images")
    args = parser.parse_args()
    main(args.source, args.colmap, args.output, args.limit, args.device, args.check, args.checkpoint, args.decoded_frames, args.input_dir)
