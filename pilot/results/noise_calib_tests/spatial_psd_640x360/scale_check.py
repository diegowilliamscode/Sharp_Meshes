import sys, shutil
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "/Users/diegowilliams/Sharp_Meshes/pilot")
import calibrate_noise as cn
out = Path(sys.argv[1]); W, H = 640, 360
t = {"alpha": 2e-3, "read_var": 4e-5, "black": 0.01}
rng = np.random.default_rng(0); n = 60
x = np.linspace(0, 1, W)[None, :, None]; y = np.linspace(0, 1, H)[:, None, None]
clean = (0.002 * (450 ** x)) * (0.75 + 0.5 * y) * np.array([0.8, 1.0, 0.6]) * 0.5 + t["black"]
sess = out / "sess"; shutil.rmtree(sess, ignore_errors=True)
cn.write_session(sess, cn.synth_frames(n, (W, H), t, 0.5, rng), n, (W, H), 1600, 2.0, "hevc_vt")
clip = cn.Clip(sess, 0.5, 20, 0); s = cn.add_spatial(cn.clip_stats(clip))
v = s["valid"].all(axis=2) & (clean[..., 1] > 0.05) & (clean[..., 1] < 0.4)
e = (s["mean"] - clean)[..., 1]
def hp(a, sig):  # remove scales coarser than sig via Gaussian blur (error map is zero-mean-ish, no ramp)
    return a - cv2.GaussianBlur(a, (0, 0), sig, borderType=cv2.BORDER_REFLECT)
print("temporal var          ", s["var"][..., 1][v].mean())
print("(mean-clean)^2 static ", (e ** 2)[v].mean())
print("(mean-shade)^2        ", ((s["mean"] - s["shade"])[..., 1] ** 2)[v].mean())
print("(shade-clean)^2       ", ((s["shade"] - clean)[..., 1] ** 2)[v].mean())
for sig in (4, 8, 16, 32, 64):
    print(f"static error finer than ~{sig}px: {(hp(e, sig) ** 2)[v].mean():.3g}")
# temporal residual of one frame: same scale split for comparison
f = next(iter(clip)); r = (cn.LUT[f] - s["mean"])[..., 1]
for sig in (8, 32):
    print(f"temporal residual finer than ~{sig}px: {(hp(r, sig) ** 2)[v].mean():.3g} of {(r ** 2)[v].mean():.3g}")
shutil.rmtree(sess)
