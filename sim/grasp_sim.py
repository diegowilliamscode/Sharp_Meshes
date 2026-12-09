"""Scripted top-down grasp of every segmented object in MuJoCo, with VLM-estimated mass and friction.

  .venv/bin/python sim/grasp_sim.py <assets> [--properties <assets>/properties.json] [--video out.mp4]

Scene: the table is the plane z = 0 (the reconstructed board surface); each object is a free body. A scene can hold
reconstructed objects (collision = CoACD convex pieces, visual = reconstructed surface; recon_objects) or the true
objects (exact sphere / cylinder / box primitives or the reference mesh at the scorer's fitted pose; truth_objects,
used by transfer.py). Mass is the VLM estimate (spread uniformly over the pieces; MuJoCo derives the inertia).
Contacts use explicit pairs: object-pad contacts take the object's friction against rubber, object-table contacts
its friction against the table.

Gripper: a floating parallel-jaw gripper (x, y, z, yaw slide/hinge joints with gravity compensation, position
control) with two force-limited fingers: 24 mm wide, 50 mm long rubber pads, up to 130 mm apart.

Grasp plan, from an object's surface points only (plan()):
  pad centre height z_g = max(top - 20 mm, pad half-length + 2 mm) so the pads clear the table and the palm clears
  the top; closing direction = the narrowest horizontal width within the pads' height band; among directions within
  3 mm of that width, the one with the most clearance from other objects; open to width + 30 mm.
Script: hover above, descend, close, lift 10 cm, hold 2 s. Success: the object rose >= 7 cm and stayed within 2 cm
(horizontally) of the gripper axis during the hold. Each object is grasped in its own episode with all objects present.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

PAD_HALF = np.array([0.004, 0.012, 0.025])  # thickness (closing axis), width, half-length (vertical)
MAX_HALF_OPEN = 0.065
GRIP_FORCE = 10.0  # N per finger (nominal; set_conditions changes it at run time)
LIFT = 0.10
# Stiffer than MuJoCo's default (0.02 s time constant), which lets a 10 N squeeze sink ~5 mm into the object
PAD_SOLREF = "0.005 1"
PAD_SOLIMP = "0.95 0.99 0.0005"
PLAN_SAMPLES = 40_000
START = (0.0, -0.05, 0.22)


def _rgb(p):
    return " ".join(f"{c:.3f}" for c in p["rgb"])


def recon_objects(assets, props):
    """Objects from segment_objects.py output: visual surface + convex collision pieces."""
    assets = Path(assets).resolve()
    report = json.loads((assets / "objects.json").read_text())
    objs = []
    for o in report["objects"]:
        p = props["objects"].get(o["name"], {}).get("properties")
        if p is None:
            print(f"  {o['name']}: no properties (not a known object); left out of the scene")
            continue
        n = o["name"]
        parts = [trimesh.load(assets / n / f, force="mesh") for f in o["convex_parts"]]
        density = p["mass_g"] / 1000 / sum(m.volume for m in parts)
        asset_xml = [f'<mesh name="{n}_vis" file="{assets / n / "visual.obj"}" inertia="shell"/>']
        geoms = [f'<geom name="{n}_vis" type="mesh" mesh="{n}_vis" contype="0" conaffinity="0" group="1" '
                 f'density="0" rgba="{_rgb(p)} 1"/>']
        coll = []
        for k, f in enumerate(o["convex_parts"]):
            asset_xml.append(f'<mesh name="{n}_p{k}" file="{assets / n / f}"/>')
            geoms.append(f'<geom name="{n}_p{k}" type="mesh" mesh="{n}_p{k}" density="{density:.3f}" '
                         f'contype="2" conaffinity="2" condim="4" group="3" rgba="{_rgb(p)} 0.5"/>')
            coll.append(f"{n}_p{k}")
        solid = trimesh.load(assets / n / "solid.obj", force="mesh")
        pts, _ = trimesh.sample.sample_surface(solid, PLAN_SAMPLES, seed=0)
        objs.append({"name": n, "props": p, "assets": asset_xml, "geoms": geoms, "coll": coll, "plan_points": pts,
                     "source": "reconstruction"})
    return objs


def truth_objects(poses, props, layout_dir, workdir):
    """True objects at the consensus poses (true_poses.py): exact primitives, or the reference mesh."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
    from score_objects import build_reference
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    objs = []
    for n, pose in poses.items():
        p = props["objects"][n]["properties"]
        spec = pose["reference"]
        ref = build_reference(spec, layout_dir)
        yaw = np.radians(pose["yaw_deg"])
        x, y = pose["xy_m"]
        T = np.eye(4)
        T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        T[:2, 3] = [x, y]
        model = ref["model"].copy()
        model.apply_transform(T)
        quat = f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"
        common = (f'name="{n}_p0" mass="{p["mass_g"] / 1000:.5f}" contype="2" conaffinity="2" condim="4" group="1" '
                  f'rgba="{_rgb(p)} 1"')
        asset_xml = []
        kind = spec["type"]
        if kind == "sphere":
            r = spec["diameter_mm"] / 2000
            g = f'<geom type="sphere" size="{r}" pos="{x} {y} {r}" {common}/>'
        elif kind == "cylinder" and not spec.get("lying"):
            r, h = spec["diameter_mm"] / 2000, spec["height_mm"] / 1000
            g = f'<geom type="cylinder" size="{r} {h / 2}" pos="{x} {y} {h / 2}" {common}/>'
        elif kind == "box":
            a, b, c = (d / 2000 for d in spec["dims_mm"])
            g = f'<geom type="box" size="{a} {b} {c}" pos="{x} {y} {c}" quat="{quat}" {common}/>'
        else:  # reference mesh in its fitted pose; MuJoCo collides with its convex hull (the lighter is convex)
            f = workdir / f"truth_{n}.obj"
            model.convex_hull.export(f)
            asset_xml.append(f'<mesh name="{n}_truth" file="{f}"/>')
            g = f'<geom type="mesh" mesh="{n}_truth" {common}/>'
        pts, _ = trimesh.sample.sample_surface(model, PLAN_SAMPLES, seed=0)
        objs.append({"name": n, "props": p, "assets": asset_xml, "geoms": [g], "coll": [f"{n}_p0"],
                     "plan_points": pts, "source": "truth", "pose": pose})
    return objs


def build_mjcf(objs, start_xyz=START):
    a, w, pairs = [], [], []
    for o in objs:
        a += o["assets"]
        mt, mr = o["props"]["friction_vs_table"], o["props"]["friction_vs_rubber"]
        for g in o["coll"]:
            pairs.append(f'<pair geom1="table" geom2="{g}" condim="4" friction="{mt:.3f} {mt:.3f} 0.003 0.0001 0.0001"/>')
            for pad in ("pad_l", "pad_r"):
                pairs.append(f'<pair geom1="{pad}" geom2="{g}" condim="4" solref="{PAD_SOLREF}" solimp="{PAD_SOLIMP}" '
                             f'friction="{mr:.3f} {mr:.3f} 0.003 0.0001 0.0001"/>')
        w.append(f'<body name="{o["name"]}"><freejoint name="{o["name"]}_free"/>' + "".join(o["geoms"]) + "</body>")
    ph = " ".join(map(str, PAD_HALF))
    sx, sy, sz = start_xyz
    return f"""<mujoco model="tabletop_grasp">
  <compiler autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/><map znear="0.01"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".97 .97 .98" rgb2=".78 .82 .88" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".92 .92 .9" rgb2=".86 .86 .84" width="512" height="512"/>
    <material name="table" texture="grid" texrepeat="16 16" reflectance="0.05"/>
    {"".join(a)}
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 0.8" dir="-0.3 0.3 -0.8" directional="true" castshadow="true"/>
    <light pos="-0.3 0.2 0.6" dir="0.3 -0.2 -0.6" directional="true" castshadow="false" diffuse=".4 .4 .4"/>
    <geom name="table" type="plane" size="0.5 0.5 0.01" material="table" contype="1" conaffinity="1"/>
    {"".join(w)}
    <body name="gripper" pos="0 0 0" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" damping="20" armature="0.1"/>
      <joint name="gy" type="slide" axis="0 1 0" damping="20" armature="0.1"/>
      <joint name="gz" type="slide" axis="0 0 1" damping="20" armature="0.1"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" damping="2" armature="0.01"/>
      <inertial pos="0 0 0.04" mass="0.4" diaginertia="1e-3 1e-3 1e-3"/>
      <geom name="palm" type="box" pos="0 0 {PAD_HALF[2] + 0.012}" size="{MAX_HALF_OPEN + 0.012} 0.016 0.01"
            rgba=".25 .25 .28 1" contype="1" conaffinity="1"/>
      <body name="finger_l" gravcomp="1">
        <joint name="fl" type="slide" axis="-1 0 0" range="0 {MAX_HALF_OPEN}" damping="5" armature="0.01"/>
        <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="pad_l" type="box" pos="-{PAD_HALF[0]} 0 0" size="{ph}" rgba=".15 .15 .15 1"
              contype="1" conaffinity="1" condim="4" friction="1 0.003 0.0001"/>
        <geom type="box" pos="-{PAD_HALF[0]} 0 {PAD_HALF[2] + 0.006}" size="{PAD_HALF[0]} {PAD_HALF[1]} 0.006"
              rgba=".5 .5 .55 1" contype="0" conaffinity="0"/>
      </body>
      <body name="finger_r" gravcomp="1">
        <joint name="fr" type="slide" axis="1 0 0" range="0 {MAX_HALF_OPEN}" damping="5" armature="0.01"/>
        <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="pad_r" type="box" pos="{PAD_HALF[0]} 0 0" size="{ph}" rgba=".15 .15 .15 1"
              contype="1" conaffinity="1" condim="4" friction="1 0.003 0.0001"/>
        <geom type="box" pos="{PAD_HALF[0]} 0 {PAD_HALF[2] + 0.006}" size="{PAD_HALF[0]} {PAD_HALF[1]} 0.006"
              rgba=".5 .5 .55 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <contact>{"".join(pairs)}</contact>
  <actuator>
    <position name="ax" joint="gx" kp="3000" dampratio="1" forcerange="-200 200"/>
    <position name="ay" joint="gy" kp="3000" dampratio="1" forcerange="-200 200"/>
    <position name="az" joint="gz" kp="3000" dampratio="1" forcerange="-200 200"/>
    <position name="ayaw" joint="gyaw" kp="20" dampratio="1" forcerange="-5 5"/>
    <position name="afl" joint="fl" kp="400" dampratio="1" forcerange="-{GRIP_FORCE} {GRIP_FORCE}"/>
    <position name="afr" joint="fr" kp="400" dampratio="1" forcerange="-{GRIP_FORCE} {GRIP_FORCE}"/>
  </actuator>
  <keyframe><key name="home" qpos="{' '.join(['0 0 0 1 0 0 0'] * len(objs))} {sx} {sy} {sz} 0 {MAX_HALF_OPEN} {MAX_HALF_OPEN}"
                 ctrl="{sx} {sy} {sz} 0 {MAX_HALF_OPEN} {MAX_HALF_OPEN}"/></keyframe>
</mujoco>"""


def make_model(objs):
    model = mujoco.MjModel.from_xml_string(build_mjcf(objs))
    return model, mujoco.MjData(model), model.pair_friction.copy()


def set_conditions(model, base_pair_friction, grip_force=GRIP_FORCE, friction_scale=1.0):
    """Grip force per finger (N) and a multiplier on every object friction, without rebuilding the model."""
    for a in ("afl", "afr"):
        model.actuator_forcerange[model.actuator(a).id] = [-grip_force, grip_force]
    model.pair_friction[:] = base_pair_friction
    model.pair_friction[:, :2] *= friction_scale


def slice_width(points, z_g, direction):
    """Width of the points within the pads' height band along a horizontal unit direction (0.5-99.5 percentile)."""
    band = points[(points[:, 2] > z_g - PAD_HALF[2]) & (points[:, 2] < z_g + PAD_HALF[2])]
    if len(band) < 20:
        return None
    lo, hi = np.percentile(band[:, :2] @ direction, [0.5, 99.5])
    return float(hi - lo)


def plan(obj, others):
    """Top-down antipodal grasp from an object's surface points (see module docstring)."""
    v = obj["plan_points"]
    top = float(np.percentile(v[:, 2], 99.5))
    z_g = max(top - 0.020, PAD_HALF[2] + 0.002)
    band = v[(v[:, 2] > z_g - PAD_HALF[2]) & (v[:, 2] < z_g + PAD_HALF[2])]
    xy = band[:, :2]
    other_xy = np.concatenate([o["plan_points"][o["plan_points"][:, 2] < z_g + PAD_HALF[2], :2] for o in others]) \
        if others else np.zeros((0, 2))
    cands = []
    for yaw in np.radians(np.arange(0, 180, 3)):
        d = np.array([np.cos(yaw), np.sin(yaw)])
        n = np.array([-d[1], d[0]])
        p, q = xy @ d, xy @ n
        lo, hi = np.percentile(p, [0.5, 99.5])
        width = hi - lo
        centre = (lo + hi) / 2 * d + np.median(q) * n
        half_open = min(MAX_HALF_OPEN, width / 2 + 0.015)
        clearance = np.inf
        if len(other_xy):  # distance from each pad's footprint (open) to the nearest other-object point
            for s in (-1, 1):
                pad_c = centre + s * (half_open + PAD_HALF[0]) * d
                rel = other_xy - pad_c
                dx = np.maximum(np.abs(rel @ d) - PAD_HALF[0], 0)
                dy = np.maximum(np.abs(rel @ n) - PAD_HALF[1], 0)
                clearance = min(clearance, float(np.min(np.hypot(dx, dy))))
        cands.append({"yaw": float(yaw), "width_m": float(width), "centre_xy": centre, "half_open": half_open,
                      "clearance_m": clearance})
    wmin = min(c["width_m"] for c in cands)
    ok = [c for c in cands if c["width_m"] <= wmin + 0.003]
    best = max(ok, key=lambda c: c["clearance_m"])
    feasible = best["width_m"] < 2 * MAX_HALF_OPEN - 0.01
    # transit above everything the planner sees, then descend vertically: hovering at this object's own top let
    # the open fingers sweep through a taller neighbour (the 95 mm deck box beside the 34 mm can)
    scene_top = max([top] + [float(np.percentile(o["plan_points"][:, 2], 99.5)) for o in others])
    transit_z = scene_top + PAD_HALF[2] + 0.03
    return {**best, "z_g": z_g, "top": top, "transit_z": transit_z, "feasible": bool(feasible)}


def plan_summary(pl):
    return {"yaw_deg": float(np.degrees(pl["yaw"])), "centre_xy_mm": (np.asarray(pl["centre_xy"]) * 1000).tolist(),
            "planned_width_mm": pl["width_m"] * 1000, "pad_centre_height_mm": pl["z_g"] * 1000,
            "top_mm": pl["top"] * 1000, "transit_height_mm": pl["transit_z"] * 1000,
            "open_to_mm": 2 * pl["half_open"] * 1000,
            "clearance_to_neighbours_mm": pl["clearance_m"] * 1000 if np.isfinite(pl["clearance_m"]) else None,
            "feasible": pl["feasible"]}


def run_episode(model, data, obj_index, objs, pl, renderer=None, cam=None, opt=None, frames=None, fps=30):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    body = model.body(objs[obj_index]["name"]).id
    others = [model.body(o["name"]).id for j, o in enumerate(objs) if j != obj_index]
    grip = model.body("gripper").id
    cx, cy = pl["centre_xy"]
    above = pl["transit_z"]
    home = data.ctrl[:3].copy()
    # (duration s, target x, y, z, yaw, finger half-opening)
    script = [(0.5, *home, 0.0, MAX_HALF_OPEN),
              (1.0, cx, cy, above, pl["yaw"], pl["half_open"]),
              (1.0, cx, cy, pl["z_g"], pl["yaw"], pl["half_open"]),
              (0.6, cx, cy, pl["z_g"], pl["yaw"], 0.0),
              (1.0, cx, cy, pl["z_g"] + LIFT, pl["yaw"], 0.0),
              (2.0, cx, cy, pl["z_g"] + LIFT, pl["yaw"], 0.0)]
    dt = model.opt.timestep
    every = max(1, int(round(1 / (fps * dt))))
    z0 = others0 = None
    prev = np.array([*home, 0.0, MAX_HALF_OPEN])
    hold_offsets = []
    step = 0
    for phase, (dur, *target) in enumerate(script):
        target = np.array(target)
        n = int(dur / dt)
        for i in range(n):
            s = min(1.0, (i + 1) / (0.8 * n)) if phase in (1, 2, 4) else 1.0
            s = 3 * s * s - 2 * s ** 3  # smoothstep
            c = prev + s * (target - prev) if phase != 3 else target
            data.ctrl[:] = [c[0], c[1], c[2], c[3], c[4], c[4]]
            mujoco.mj_step(model, data)
            step += 1
            if phase == 0 and i == n - 1:
                z0 = float(data.xipos[body][2])
                others0 = data.xipos[others].copy()
            if phase == 5:
                hold_offsets.append(float(np.linalg.norm(data.xipos[body][:2] - data.xpos[grip][:2])))
            if renderer is not None and step % every == 0:
                renderer.update_scene(data, camera=cam, scene_option=opt)
                frames.append(renderer.render().copy())
        prev = target
    rise = float(data.xipos[body][2]) - z0
    max_off = max(hold_offsets)
    gap = float(data.qpos[model.joint("fl").qposadr[0]] + data.qpos[model.joint("fr").qposadr[0]])
    disturbed = float(np.max(np.linalg.norm(data.xipos[others] - others0, axis=1))) if others else 0.0
    return {"success": bool(rise >= 0.07 and max_off <= 0.02), "rise_m": rise, "max_hold_offset_m": max_off,
            "final_finger_gap_m": gap, "max_neighbour_displacement_m": disturbed}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", type=Path)
    ap.add_argument("--properties", type=Path)
    ap.add_argument("--video", type=Path, help="mp4 of all episodes")
    ap.add_argument("--gif", type=Path, help="small GIF of all episodes")
    ap.add_argument("--show-collision", action="store_true", help="render the convex pieces instead of the surface")
    ap.add_argument("--out", type=Path, help="results JSON (default <assets>/../grasp_results.json)")
    args = ap.parse_args()
    props = json.loads((args.properties or args.assets / "properties.json").read_text())
    objs = recon_objects(args.assets, props)
    (args.assets.parent / "scene.xml").write_text(build_mjcf(objs))
    model, data, _ = make_model(objs)
    print(f"model: {model.nbody} bodies, {model.ngeom} geoms, {model.npair} contact pairs")
    for o in objs:
        b = model.body(o["name"])
        print(f"  {o['name']:15s} mass {model.body_mass[b.id] * 1000:6.1f} g (VLM {o['props']['mass_g']:.1f} g)  "
              f"mu pad {o['props']['friction_vs_rubber']:.2f} table {o['props']['friction_vs_table']:.2f}")

    renderer = cam = opt = None
    frames = []
    if args.video or args.gif:
        renderer = mujoco.Renderer(model, 540, 960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, -0.01, 0.06]
        cam.distance, cam.azimuth, cam.elevation = 0.36, -65, -24
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 0, 1, 1, 0, 0] if args.show_collision else [1, 1, 1, 0, 0, 0]
    results = {}
    for i, o in enumerate(objs):
        pl = plan(o, [x for j, x in enumerate(objs) if j != i])
        rec = {"plan": plan_summary(pl)}
        if pl["feasible"]:
            rec.update(run_episode(model, data, i, objs, pl, renderer, cam, opt, frames))
        else:
            rec["success"] = False
        results[o["name"]] = rec
        r = rec
        print(f"{o['name']:15s} {'OK  ' if r['success'] else 'FAIL'} width {r['plan']['planned_width_mm']:5.1f} mm "
              f"yaw {r['plan']['yaw_deg']:5.0f}  rise {r.get('rise_m', 0) * 1000:5.1f} mm  "
              f"hold drift {r.get('max_hold_offset_m', 0) * 1000:4.1f} mm  gap {r.get('final_finger_gap_m', 0) * 1000:5.1f} mm")
    out = args.out or args.assets.parent / "grasp_results.json"
    out.write_text(json.dumps({"assets": str(args.assets), "properties_source": props.get("source"),
                               "gripper": {"max_opening_mm": 2 * MAX_HALF_OPEN * 1000, "grip_force_N_per_finger": GRIP_FORCE,
                                           "pad_mm": (2 * PAD_HALF * 1000).tolist()},
                               "results": results}, indent=1))
    print(f"wrote {out}")
    if frames and args.video:
        import cv2
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        print(f"wrote {args.video} ({len(frames)} frames)")
    if frames and args.gif:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((480, 270)) for f in frames[::2]]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=66, loop=0)
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
