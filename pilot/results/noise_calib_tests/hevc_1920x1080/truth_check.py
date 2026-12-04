"""Compare temporal variance (what calibrate_noise measures) with true per-frame error vs the clean scene, after HEVC."""
import sys, shutil, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/diegowilliams/Sharp_Meshes/pilot")
import calibrate_noise as cn

out = Path(sys.argv[1]); codec = sys.argv[2]; W, H = map(int, sys.argv[3].split("x"))
t = {"alpha": 2e-3, "read_var": 4e-5, "black": 0.01}
n = 75
rng = np.random.default_rng(0)
x = np.linspace(0, 1, W)[None, :, None]; y = np.linspace(0, 1, H)[:, None, None]
clean = (0.002 * (450 ** x)) * (0.75 + 0.5 * y) * np.array([0.8, 1.0, 0.6]) * 0.5 + t["black"]
sess = out / "sess"
if sess.exists():
    shutil.rmtree(sess)
cn.write_session(sess, cn.synth_frames(n, (W, H), t, 0.5, rng), n, (W, H), 1600, 2.0, codec)
clip = cn.Clip(sess, 0.5, 20, 0)
s = cn.clip_stats(clip)
mse = np.zeros_like(clean)
for f in clip:
    mse += (cn.LUT[f] - clean) ** 2
mse /= clip.n
bias2 = (s["mean"] - clean) ** 2
v = s["valid"].all(axis=2)
mu = clean[..., 1][v]
edges = np.quantile(mu, np.linspace(0, 1, 11))
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (mu >= lo) & (mu < hi)
    model = t["alpha"] * (mu[m] - t["black"]) + t["read_var"]
    rows.append({"mu": float(mu[m].mean()), "sensor_var": float(model.mean()),
                 "temporal_var": float(s["var"][..., 1][v][m].mean()),
                 "frame_mse_vs_clean": float(mse[..., 1][v][m].mean()),
                 "temporal_mean_bias2": float(bias2[..., 1][v][m].mean())})
for r in rows:
    print({k: (round(v, 7) if k == "mu" else f"{v:.3g}") for k, v in r.items()},
          "mse/temporal=%.2f" % (r["frame_mse_vs_clean"] / r["temporal_var"]))
json.dump(rows, open(out / f"truth_check_{codec}_{W}x{H}.json", "w"), indent=1)
shutil.rmtree(sess)
