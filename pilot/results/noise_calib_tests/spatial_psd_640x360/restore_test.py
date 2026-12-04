import sys, json, subprocess, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "/Users/diegowilliams/Sharp_Meshes/pilot")
import calibrate_noise as cn, restore_bm3d as rb, bm3d
SP = Path(sys.argv[1]); W, H = 640, 360
calib = SP / "sp640" / "calib_hevc_vt" / "calibration.json"
# 1) identity cross-spectrum reproduces bm3d_rgb(sigma_psd=1)
rng = np.random.default_rng(1)
stab = rng.normal(0, 1, (96, 128, 3)) + np.linspace(5, 40, 128)[None, :, None]
ref = bm3d.bm3d_rgb(stab, sigma_psd=1.0)
z, imax, imin, _, a = bm3d.rgb_to(stab, "opp")
eye = np.einsum("yx,ij->ijyx", np.ones((64, 64)), np.eye(3))
psd = rb.opponent_psd(eye, stab.shape[:2], a)
mine = bm3d.rgb_to(bm3d.bm3d(z, psd / ((imax - imin) ** 2)[None, None, :], "np"), "opp", True, imax, imin)[0]
print("white-PSD equivalence: max |diff| =", float(np.abs(mine - ref).max()), " (signal range", float(stab.max() - stab.min()), ")")
# 2) textured synthetic source at the calibrated condition, HEVC at phone bpp
t = {"alpha": 2e-3, "read_var": 4e-5, "black": 0.01}
yy, xx = np.mgrid[0:H, 0:W] / 40.0
tex = 0.5 + 0.25 * np.sin(xx * 2.1) * np.cos(yy * 1.3) + 0.15 * np.sign(np.sin(xx * 0.7 + yy * 0.4))
clean_lin = np.clip(tex[..., None] * np.array([0.35, 0.45, 0.3]) * (0.4 + 0.6 * xx[..., None] / xx.max()), 0, 1) + t["black"]
def frames(n):
    for _ in range(n):
        zz = t["black"] + t["alpha"] * rng.poisson((clean_lin - t["black"]) / t["alpha"]) + rng.normal(0, t["read_var"] ** 0.5, clean_lin.shape)
        yield np.round(cn.linear_to_srgb(zz) * 255).astype(np.uint8)
src = SP / "rsrc"; cn.write_session(src, frames(10), 10, (W, H), 1600, 2.0, "hevc_vt")
col = SP / "rcol"; (col / "images").mkdir(parents=True)
cap = cv2.VideoCapture(str(src / "wide.mp4")); ok, f0 = cap.read(); cap.release()
cv2.imwrite(str(col / "images" / "f0.png"), cv2.resize(f0, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
(col / "selected_frames.json").write_text(json.dumps([{"frame_index": 0, "image": "f0.png"}, {"frame_index": 1, "image": "f1.png"}]))
clean8 = cn.linear_to_srgb(clean_lin)
def psnr(img):
    return 10 * np.log10(1 / np.mean((img - clean8) ** 2))
print("noisy decoded frame PSNR vs clean: %.2f dB" % psnr(cv2.cvtColor(f0, cv2.COLOR_BGR2RGB) / 255))
for tag, extra in [("white_temporal(old)", ["--psd", "white", "--noise-fit", "temporal"]),
                   ("psd_temporal", ["--noise-fit", "temporal"]), ("psd_spatial(default)", []), ("uncalibrated", None)]:
    out = SP / f"rout_{tag.split('(')[0]}"
    cmd = [sys.executable, "pilot/restore_bm3d.py", str(src), str(col), str(out), "--limit", "1"]
    if extra is not None:
        cmd += ["--calibration", str(calib)] + extra
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(tag, "FAILED", r.stderr[-1500:]); continue
    img = cv2.cvtColor(cv2.imread(str(out / "full" / "f0.png")), cv2.COLOR_BGR2RGB) / 255
    rec = json.loads((out / "restoration.json").read_text())
    fr = rec["frames"][0]
    print(f"{tag:22s} PSNR {psnr(img):.2f} dB  {time.time() - t0:.1f}s  method={rec['method'][:14]} fit={fr.get('noise_fit')} "
          f"psd={fr.get('psd_array')} stabvar={np.round(fr.get('psd_stabilized_variance') or [], 3).tolist()}")
    if tag.startswith("psd_spatial"):
        print("   record keys:", sorted(k for k in fr if k.startswith("psd") or k in ("noise_fit", "calibration_condition")),
              "| summary psd_mode:", rec["psd_mode"], rec["noise_fit_mode"])
