"""Decode the COLMAP-selected frames of a session once, as lossless full-resolution PNGs.

Every restorer on the cluster reads these PNGs (restore_bm3d.py / deblur_gyro_rltv.py --input-dir,
deblur_nafnet.py --decoded-frames), so all variants of a pass start from identical pixels. Each
frame is checked byte-for-byte: its 0.5x INTER_AREA resize must equal the original variant's
COLMAP image written by reconstruct_pilot.py. (A Linux OpenCV/FFmpeg decode failed this check on
frame zero of the box pass, so decode on the machine that made the original variant.)

Output: <output>/full/<name>.png and <output>/decode.json (per-file SHA-256, decoder versions).
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np


def decode(source, colmap, output):
    selected = json.loads((colmap / "selected_frames.json").read_text())
    wanted = {item["frame_index"]: item["image"] for item in selected}
    output.mkdir(parents=True, exist_ok=False)
    (output / "full").mkdir()
    capture = cv2.VideoCapture(str(source / "wide.mp4"))
    files, index = {}, 0
    try:
        while wanted:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before frames {sorted(wanted)[:5]}")
            name = wanted.pop(index, None)
            index += 1
            if name is None:
                continue
            original = cv2.imread(str(colmap / "images" / name))
            if original is None or not np.array_equal(original, cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)):
                raise ValueError(f"Decoded frame does not match original variant for {name}")
            path = output / "full" / name
            if not cv2.imwrite(str(path), frame):
                raise IOError(f"Could not write {path}")
            if not np.array_equal(cv2.imread(str(path)), frame):
                raise IOError(f"PNG round trip changed {name}")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        capture.release()
    report = {"source": str(source), "colmap": str(colmap), "frames": len(files),
              "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
              "check": "0.5x INTER_AREA resize equals original COLMAP image byte-for-byte; PNG round trip exact",
              "opencv": cv2.__version__, "host": {"machine": platform.machine(), "system": platform.system()},
              "sha256": files}
    (output / "decode.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"decoded {len(files)} frames into {output / 'full'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Sensor Recorder session folder with wide.mp4")
    parser.add_argument("colmap", type=Path, help="original variant folder with images/ and selected_frames.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    decode(args.source, args.colmap, args.output)
