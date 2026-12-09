"""Video of the grasp transfer test for one mesh: plan on the reconstruction, execute on the true objects.

  .venv/bin/python sim/transfer_video.py <assets> <pass> <out.mp4> [--focus tennis_ball] [--label "T08, BM3D"]
      [--follow] [--cam-distance 0.42]

Clips, all at the nominal 10 N per finger and the estimated friction:
  1. focus object: its plan executed on the reconstruction (what the planner expects);
  2. the same plan executed on the true objects;
  3. control: the plan made from the true object, executed on the true objects;
  4. every other object: plan from the reconstruction, executed on the true objects.
The captions report rise and the largest displacement of any other object, measured in that clip.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_sim as gs  # noqa: E402

W, H = 960, 540


def caption(frames, lines, colour=(255, 255, 255)):
    for f in frames:
        cv2.rectangle(f, (0, 0), (W, 30 + 30 * (len(lines) - 1)), (0, 0, 0), -1)
        for k, t in enumerate(lines):
            cv2.putText(f, t, (14, 22 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour if k == 0 else (200, 200, 200),
                        1, cv2.LINE_AA)


CAM = {"follow": False, "distance": 0.42}


def clip(model, data, objs, i, pl, fr):
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    # default: the whole board from one side. --follow (for small objects such as dice): aim between the grasp and
    # the lift height, from the side of the object away from the board centre, so its neighbours stay behind it
    cam.distance, cam.azimuth, cam.elevation = CAM["distance"], -65, -30
    if CAM["follow"]:
        cx, cy = pl["centre_xy"]
        cam.lookat[:] = [cx, cy, 0.06]
        if np.hypot(cx, cy) > 0.03:  # MuJoCo puts the camera at lookat - distance * forward(azimuth, elevation)
            cam.azimuth = float(np.degrees(np.arctan2(-cy, -cx)))
    else:
        cam.lookat[:] = [0.0, -0.01, 0.05]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    gs.set_conditions(model, fr)
    frames = []
    r = gs.run_episode(model, data, i, objs, pl, renderer, cam, opt, frames)
    renderer.close()
    return [np.ascontiguousarray(f) for f in frames], r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", type=Path)
    ap.add_argument("pass_name")
    ap.add_argument("out", type=Path)
    ap.add_argument("--focus", default="tennis_ball")
    ap.add_argument("--label", default=None)
    ap.add_argument("--properties", type=Path, default=Path("sim/out/g2_ref_openmvs/assets/properties.json"))
    ap.add_argument("--true-poses", type=Path, default=Path("sim/out/true_poses_group2.json"))
    ap.add_argument("--layout-dir", type=Path, default=Path("pilot/results/score_objects_tests/group2"))
    ap.add_argument("--follow", action="store_true", help="centre the camera on each planned grasp")
    ap.add_argument("--cam-distance", type=float, default=0.42)
    args = ap.parse_args()
    CAM.update(follow=args.follow, distance=args.cam_distance)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    label = args.label or args.pass_name
    props = json.loads(args.properties.read_text())
    poses = json.loads(args.true_poses.read_text())["passes"][args.pass_name]
    recon = gs.recon_objects(args.assets, props)
    truth = gs.truth_objects(poses, props, args.layout_dir, args.out.parent / (args.out.stem + "_truth"))
    r_model, r_data, r_fr = gs.make_model(recon)
    t_model, t_data, t_fr = gs.make_model(truth)
    rn = [o["name"] for o in recon]
    tn = [o["name"] for o in truth]

    def recon_plan(n):
        j = rn.index(n)
        return gs.plan(recon[j], [x for k, x in enumerate(recon) if k != j])

    def truth_plan(n):
        i = tn.index(n)
        return gs.plan(truth[i], [x for k, x in enumerate(truth) if k != i])

    def stats(r):
        return (f"rise {r['rise_m'] * 1000:.0f} mm, {'LIFTED' if r['success'] else 'NOT LIFTED'};  "
                f"largest move of another object {r['max_neighbour_displacement_m'] * 1000:.0f} mm")

    nice = lambda n: n.replace("_", " ")  # noqa: E731
    # frames are written as each clip finishes: holding the whole video (~1.5 MB a frame) needs gigabytes
    if shutil.which("ffmpeg"):  # H.264 plays everywhere; OpenCV's mp4v (MPEG-4 part 2) often does not
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                               "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                               "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
        put = lambda fm: ff.stdin.write(fm.tobytes())  # noqa: E731
    else:
        ff = None
        vw = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
        put = lambda fm: vw.write(cv2.cvtColor(fm, cv2.COLOR_RGB2BGR))  # noqa: E731
    count = [0]

    def emit(frames):
        for fm in frames:
            put(fm)
        count[0] += len(frames)

    f = args.focus
    pr, pt = recon_plan(f), truth_plan(f)
    fr, r = clip(r_model, r_data, recon, rn.index(f), pr, r_fr)
    caption(fr, [f"1/3  {label}: {nice(f)} - plan from the reconstruction, run ON THE RECONSTRUCTION",
                 f"what the planner expects.  closes at {np.degrees(pr['yaw']):.0f} deg, width {pr['width_m'] * 1000:.0f} mm, "
                 f"clearance it sees {pr['clearance_m'] * 1000:.0f} mm", stats(r)])
    emit(fr)
    fr, r = clip(t_model, t_data, truth, tn.index(f), pr, t_fr)
    caption(fr, [f"2/3  same plan, run ON THE TRUE OBJECTS", "exact primitives at the measured poses", stats(r)],
            colour=(120, 200, 255) if r["max_neighbour_displacement_m"] > 0.01 else (255, 255, 255))
    emit(fr)
    fr, r = clip(t_model, t_data, truth, tn.index(f), pt, t_fr)
    caption(fr, [f"3/3  control: plan from the TRUE {nice(f)}, run on the true objects",
                 f"closes at {np.degrees(pt['yaw']):.0f} deg, width {pt['width_m'] * 1000:.0f} mm, "
                 f"clearance {pt['clearance_m'] * 1000:.0f} mm", stats(r)])
    emit(fr)
    for n in tn:
        if n == f or n not in rn:
            continue
        fr, r = clip(t_model, t_data, truth, tn.index(n), recon_plan(n), t_fr)
        caption(fr, [f"{label}: {nice(n)} - plan from the reconstruction, run on the true objects", stats(r)])
        emit(fr)
    if ff is not None:
        ff.stdin.close()
        if ff.wait() != 0:
            raise SystemExit("ffmpeg failed")
    else:
        vw.release()
    print(f"wrote {args.out} ({count[0]} frames, {count[0] / 30:.0f} s)")


if __name__ == "__main__":
    main()
