# Reconstruction → simulation prototype

Segment the objects out of a metric tabletop reconstruction, estimate their physical properties with a
vision-language model, and pick each one up with a scripted gripper in MuJoCo.

```
mesh (OpenMVS / 3DGS-TSDF)  ──segment_objects.py──▶  per-object visual + solid + convex pieces
camera frames + poses       ──estimate_properties.py─▶  mass, friction, restitution (Claude)
both                        ──grasp_sim.py──────────▶  MJCF scene, scripted grasps, results + video
```

## Run (scene 2, bright reference, OpenMVS)

```bash
G=pilot/results/score_objects_tests/group2
.venv/bin/python sim/segment_objects.py $G/meshes/4ms_400_long/original/openmvs/scene_dense_mesh.ply \
  $G/metric/4ms_400_long/scale.json $G/metric/4ms_400_long/sparse/0 sim/out/g2_ref_openmvs/assets \
  --layout $G/layout_scene2.json
.venv/bin/python sim/estimate_properties.py sim/out/g2_ref_openmvs/assets $G/frames \
  $G/metric/4ms_400_long/sparse/0 --glob 'ref_*.png'          # needs ANTHROPIC_API_KEY; --crops-only without
.venv/bin/python sim/grasp_sim.py sim/out/g2_ref_openmvs/assets --video sim/out/g2_ref_openmvs/grasps.mp4
```

The reference-pass meshes are not in git; copy them from the PVC
(`/data/sharp_meshes/heldout_20261202/group2/4ms_400_long/recon/original/{openmvs/scene_dense_mesh.ply,gs3d/mesh/fuse_post.ply}`)
through the sync pod. Packages: `sim/requirements.txt`.

## What each step does

- **Segmentation** (`segment_objects.py`) works in the scorer's board frame (`pilot/score_objects.py`), with the
  reconstructed board surface at z = 0. Surface more than 3 mm above the board is binned on a 2 mm grid and
  clustered in three steps:
  1. **Seeds.** Cells that rise above 10 mm. Shorter things are not graspable by this gripper. Ring-shaped
     footprints, from objects with a missing top, are closed and filled.
  2. **Neck split.** Each seed footprint is cut at narrow necks by a watershed of its distance transform, with one
     marker per distance dome that stands at least 6 mm above its saddle. The dim pass reconstructs a 25 mm-high
     membrane between the ball and the can. A single height cut (v1) merged the two into one object.
  3. **Growth.** Lower surface joins the nearest seed within 4 mm, so low skirts on the board do not bridge
     neighbours.

  The layout file only names the clusters. A membrane that survives the split stays attached to one object, as it
  would for any geometry-only segmenter. Each object gets:
  - `visual.obj`: the reconstructed surface.
  - `solid.obj`: a watertight height-field solid, the top surface extruded down to the table.
  - `parts/*.obj`: CoACD convex pieces of the solid, used for collision.
  - Grasp-relevant widths measured from the surface points.
- **Properties** (`estimate_properties.py`) projects each object's box into the pass's frames, crops the frame where
  the object is largest, and asks `claude-opus-5-5` for a schema-validated estimate: identity, material, mass with a
  range, friction against rubber and against the table, restitution, colour and its reasoning. The crop and prompt
  are saved with the answer. Server-side refusal fallback (`fallbacks="default"`) is on.
- **Simulation** (`grasp_sim.py`): each object is a free body with the VLM mass spread over its convex pieces.
  Explicit contact pairs give pad contacts the friction against rubber and table contacts the friction against the
  table. The gripper floats (x, y, z, yaw), opens to 130 mm, has 24 × 50 mm rubber pads and squeezes with 10 N per
  finger. The grasp is planned from the collision solid only: close across the narrowest width at the pads' height,
  and when widths tie, take the direction with the most clearance from neighbours. Each episode moves the open
  gripper above the tallest object the planner sees, descends vertically, closes, lifts 10 cm and holds for 2 s. Success means the object rose at least 7 cm and drifted no more than 2 cm
  during the hold.

## First result (`sim/out/g2_ref_openmvs/`)

All four objects lifted and held: tennis ball, tuna can, card-deck box and BIC lighter, with hold drift ≤ 0.9 mm.
The properties in `assets/properties.json` were **filled in by hand in a Claude Code session** from the same crops
and prompts, because no API credentials were set. Rerun step 2 to get API estimates.

## Grasp transfer test (plan on the reconstruction, execute on the truth)

`transfer.py` runs the proposal's transfer test on one mesh:
1. Segment the mesh.
2. Plan each grasp on the reconstructed object. The planner sees nothing else.
3. Execute that grasp in a MuJoCo scene of the **true** objects: exact sphere, cylinder and box primitives, plus the
   lighter's reference model.
4. Control: run the same planner on the true objects themselves.

For every grasp it finds the lowest grip force per finger that still lifts and holds, at the estimated friction
and at half of it. It also records the plan's geometric errors: width at the pad height, centre offset along and
across the closing direction, and top height.

The true poses come from `true_poses.py`. For each pass it takes the consensus of the scorer's reference fits over
every run of that pass: all chains and all three backends, with the median position and a symmetry-aware mean yaw.
Positions agree to about 1 mm across runs. The lighter's yaw spreads by up to 20°, because fits to its one-sided
shell are poorly constrained.

Cluster run: one indexed task per scene-2 OpenMVS mesh, with code and inputs in `sim_20261205/` on the PVC.

```bash
kubectl --context nautilus create -f sim/cluster/job_transfer_v3.yaml   # tasks: sim/cluster/tasks_group2_v3.json
# copy <PVC>/heldout_20261202/sim_20261205/out_v3/*/{transfer.json,segment.log,assets/objects.json} back, then:
.venv/bin/python sim/summarise_transfer.py sim/out/transfer_cluster_v3 sim/out/transfer_group2_v3
# video of one mesh (needs that mesh's full assets/ folder from the PVC):
.venv/bin/python sim/transfer_video.py sim/out/transfer_cluster_v3/T08__bm3d/assets T08 sim/out/transfer_T08_bm3d.mp4 --label "T08, BM3D"
```

Check on the physics: the minimum forces found match the antipodal friction limit 2·μ·F ≥ m·g. For the can,
1.67 N / (2 × 0.6) = 1.39 N, and the search found 1.5 N, the next force level up.

### Results (scene 2: 25 OpenMVS meshes × 4 objects; `sim/out/transfer_group2_v3.md`)

| object | lifted (recon plan / control) | min force μ×1 / μ×0.5, recon plan = control | median width error | median centre offset | neighbour moved > 10 mm (recon plan / control) |
|---|---|---|---|---|---|
| BIC lighter | 25/25 / 25/25 | 0.25 / 0.5 N | +1.5 mm | 1.3 mm | 0 / 0 |
| card-deck box | 25/25 / 25/25 | 1 / 2 N | +2.6 mm | 1.4 mm | 0 / 0 |
| tennis ball | 25/25 / 25/25 | 0.5 / 1 N | +2.8 mm | 0.9 mm | **4** / 0 |
| tuna can | 25/25 / 25/25 | 1.5 / 3 N | +3.6 mm | 1.8 mm | 0 / 0 |

- **Every grasp planned on a reconstruction lifted the true object, at both friction levels.** On every mesh it
  needed exactly the control's minimum force. Plan errors are a few millimetres: widths are off by −1.2 to +4.8 mm
  (almost always too wide) and centres are off by about 1–2 mm (7.7 mm worst, the dim-pass can). Against a gripper that opens 30 mm
  past the planned width, and a force grid in steps of about 1.5×, none of this matters. On this scene, the
  restoration chain and exposure make no difference to grasp success or grip force.
- **The one transfer effect is collateral.** On 4 T08 meshes (BM3D, GoPro, RLTV, RLTV+SIDD), the reconstructed
  ball is stretched along v (81–97 mm instead of 67 mm). Its narrowest direction then points at the can, and the
  planner accepts that direction even though it sees zero clearance there: it ranks by width first and uses
  clearance only to break ties. On the true scene, the outer finger shoves the can 62–73 mm at the nominal 10 N.
  The ball is still lifted, so success rates alone miss this. The control closes at 93° and never touches
  anything.
- **Segmentation was the failure mode before it was fixed.** v1, with a single 3 mm height cut, lost 15 of 100
  objects:
  - the ball and can on all five dim-pass chains and on T04 GoPro;
  - the lighter on three dim chains.

  Each time, a reconstructed membrane or skirt joined neighbours into one cluster. The v2 segmentation
  (above) separates all 100. Results are in `sim/out/transfer_group2.md` (v1) and `transfer_group2_v2.md`.
- **v2 → v3:** v2 had a controller bug. The gripper hovered at the target's own height, so on can grasps the open
  fingers swept through the 95 mm deck box. That gave 67 mm of disturbance on most can grasps, including 5 of the 25
  control plans, so it was not a reconstruction effect. v3 transits above the tallest object and reuses the v2 segmentations.

## Episodes rendered inside the Gaussian splat (`splat_video.py`)

`splat_video.py` re-runs the transfer episodes in MuJoCo and renders them with the pass's trained 3DGS instead of
MuJoCo graphics. Each object's Gaussians move rigidly with its simulated body. With `--mesh`, it writes a second
video with the reconstructed mesh fading in and out, like `pilot/splat_mesh_overlay.py`. It is heavy, so it runs
on a GPU pod; a frame takes about 3 s on an RTX 2080 Ti.

```bash
# check frames (PNGs), then the full videos; paths are inside the manifest
sed 's/value: "EXTRA_ARGS"/value: "--frames 40,440"/' sim/cluster/job_splat_video.yaml | kubectl --context nautilus create -f -
sed 's/value: "EXTRA_ARGS"/value: ""/' sim/cluster/job_splat_video.yaml | kubectl --context nautilus create -f -
```

Artifact clean-up:
- **Object Gaussians.** They are selected by the true object's footprint, within 6 mm of the true shape at its
  true pose. The blobs the splat invents for the ground under each object, which no camera saw, are dropped.
  Otherwise they hang under a lifted object or stay behind as a ghost.
- **Depth-correct compositing.** Opaque geometry is rasterized first, and the splat stops accumulating at that
  depth. The opaque geometry is:
  - the gripper;
  - a board plane, plus a paper-coloured fill under each object's true footprint, which covers the spot an object
    leaves even at the edge of the paper;
  - a backing inside each object: its true shape in the object's mean colour. It fills the unseen underside of a
    tipped or lifted object. Splats up to 8 mm behind it still count, so the object's surface texture is kept.
- **Colours.** The board and table colours are measured from a rendered frame, not from the Gaussians' base colour,
  which reads much darker.
- **Viewpoint.** The camera is a training view pulled back 14 cm and raised 6 cm. From there, everything in front
  of and beside the board is smeared. That splat is dropped and a flat table plane stands in for it, along with
  splats nearer than the original view. The table and wall behind the board are kept.

Still baked in: lighting and shadows. An object's shadow stays on the table when it is lifted, and the specular
highlights on the can lid turn with the can.

## Known limitations

- **The solid is a height field.** Overhangs are filled: the ball is a dome on a cylinder, and the deck box's poorly
  reconstructed top shows slots in its convex pieces.
- **Missing glossy surfaces stay missing.** The lighter's collision solid is 16.7 mm thick where the real lighter is
  15 mm, and one side comes from interpolation.
- **The truth is only as good as the layout.** It uses nominal published sizes, not caliper measurements; the deck
  box's 91 mm height in particular is suspect. Its pose is a consensus of fits to the reconstructions.
- **Mass and friction are the same estimates in both scenes**, so the transfer test isolates geometry error.
- **No arm, no sensor noise and an idealised controller.** The transfer test sweeps grip force and halves friction,
  but mass is not varied, and the properties are hand-filled, not VLM output. The transfer finding (recon plan =
  control at every force level) is about geometry only.
- **The planner ranks by width, then clearance.** It will accept a closing direction with zero clearance, which is
  what lets the stretched T08 ball grasps hit the can. A minimum-clearance constraint would avoid it; it was left
  out so the test reports what the reconstruction does to the planner as written.
- **Coarse force grid.** Steps of about 1.5× between 0.25 and 10 N, so the penalty resolution is one grid step.
  Every recon plan matched its control exactly, so a finer grid may still find small differences.
- **One scene.** Four convex, well-separated objects on a flat board. Clutter, thin or deformable objects, and
  failure modes that need an object-level prior are untested.
