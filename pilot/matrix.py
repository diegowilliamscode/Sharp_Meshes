"""Held-out experiment matrix: task list, one-task worker, and Nautilus Indexed Job manifests.

Layout under ROOT (on the ddw004-datasets PVC, e.g. /data/sharp_meshes/heldout_20261202):

  dataset.json                       passes: {"scene", "pass", "degraded": bool}
  code/pilot/...                     this repository's pilot/ (scripts, colab/, vendor/NAFNet with weights)
  calib/calibration.json             pilot/calibrate_noise.py output (optional until it exists)
  envs/py, envs/gs, envs/openmvs     restorer venv, gsplat venv, OpenMVS conda env (made by stage `setup`)
  <scene>/<pass>/session/            unmodified Sensor Recorder export (wide.mp4, wide_info.csv, gyro)
  <scene>/<pass>/colmap/             original variant from the Mac (images/, sparse/, selected_frames.json)
  <scene>/<pass>/metric/             scaled model (sparse/0, scale.json) from pilot/scale_reconstruction.py
  <scene>/<pass>/decoded/full/       pilot/decode_frames.py output (byte-checked full-resolution PNGs)
  <scene>/<pass>/variants/<chain>/   restorer output: full/, images/, restoration.json
  <scene>/<pass>/recon/<chain>/      openmvs/ (fixed pose), gs3d/ (fixed pose), e2e/ (own COLMAP + scale)
  status/<task>.json, status/<task>.log

A chain names restorers in the order applied, e.g. "bm3d+rltv" = BM3D first, then gyro RL-TV.
Run key (manifest): dataset version, scene, pass, chain, pose mode, backend, config hash.

Usage:
  matrix.py plan  ROOT_LOCAL_DATASET_JSON --root /data/... --out jobs/   writes manifest.json, tasks_<stage>.json, job YAMLs
  matrix.py run   --root /data/... --stage STAGE --index I                (inside a pod; I = JOB_COMPLETION_INDEX)
  matrix.py status --root /data/...                                       summary of status/*.json
Stages: setup, prepare (per pass: capture checks, COLMAP, ArUco scale, byte-checked decode), restore1-gpu, restore1-cpu, merge1, restore2-gpu, restore2-cpu, merge2, recon-gpu, recon-cpu.
Every task is idempotent: it is skipped when its output marker exists, and refuses to overwrite.
"""

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

DATASET_VERSION = "heldout_20261202"
DENOISERS = ("bm3d", "sidd")
DEBLURRERS = ("rltv", "gopro")
SINGLES = [("gopro",), ("sidd",), ("rltv",), ("bm3d",)]
CASCADES = [(d, b) for d in DENOISERS for b in DEBLURRERS] + [(b, d) for d in DENOISERS for b in DEBLURRERS]
GPU_STEPS = {"gopro", "sidd", "rltv"}
BM3D_FRAMES_PER_SHARD = 3
IMAGE = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel"
# gsplat has prebuilt wheels only for Python 3.10; this image is 3.11, so use the PyPI build and JIT-compile
# its CUDA kernels once into a shared cache for every GPU architecture in the pool.
GS_ENV = ("export GSPLAT_WHL=jit TORCH_EXTENSIONS_DIR={root}/envs/torch_ext "
          "TORCH_CUDA_ARCH_LIST='7.0;7.5;8.0;8.6;8.9+PTX' MAX_JOBS=3")
NAMESPACE = "ucsdarclab"
PVC = "ddw004-datasets"
GPU_PRODUCTS = ["NVIDIA-GeForce-RTX-3090", "NVIDIA-GeForce-RTX-4090", "NVIDIA-A10", "NVIDIA-L4", "NVIDIA-L40",
                "NVIDIA-L40S", "NVIDIA-RTX-A6000", "NVIDIA-RTX-A5000", "NVIDIA-A40", "NVIDIA-RTX-5000-Ada-Generation",
                "NVIDIA-RTX-4000-Ada-Generation", "NVIDIA-TITAN-RTX", "Quadro-RTX-6000", "NVIDIA-GeForce-RTX-2080-Ti",
                "Tesla-V100-SXM2-32GB", "Tesla-V100-SXM2-16GB", "Tesla-V100-PCIE-16GB"]
A100_PRODUCTS = ["NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe", "NVIDIA-A100-PCIE-40GB", "NVIDIA-A100-SXM4-40GB"]
# The shared gsplat JIT cache in envs/torch_ext has no sm_70/sm_75 kernels despite TORCH_CUDA_ARCH_LIST:
# on 2026-12-03 every gs3d task on a V100 or RTX 2080 Ti died with "no kernel image is available for execution
# on the device", while A100, L40, A10 and RTX 3090 succeeded. Recon GPU stages (which hold gs3d) therefore
# exclude Volta/Turing cards; restore GPU stages keep the full pool.
PRE_AMPERE_PRODUCTS = {"NVIDIA-TITAN-RTX", "Quadro-RTX-6000", "NVIDIA-GeForce-RTX-2080-Ti",
                       "Tesla-V100-SXM2-32GB", "Tesla-V100-SXM2-16GB", "Tesla-V100-PCIE-16GB"}
GS_GPU_PRODUCTS = [p for p in GPU_PRODUCTS if p not in PRE_AMPERE_PRODUCTS]
BAD_NODES = ["node-2-3.sdsc.optiputer.net"]  # nvidia-smi wedged on 2026-11-20
CONFIG = {"bm3d_frames_per_shard": BM3D_FRAMES_PER_SHARD, "nafnet_tile": 384, "nafnet_overlap": 64,
          "openmvs": "InterfaceCOLMAP + DensifyPointCloud --resolution-level 0 + ReconstructMesh (unrefined)",
          "gsplat": "v1.5.3 simple_trainer default, 30k steps, test_every 8, TSDF 2 mm / 1 cm / 1 m",
          "e2e": "pilot/sfm_images.py + pilot/scale_reconstruction.py --marker-side-mm 42"}
CONFIG_HASH = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]


def chain_name(chain):
    return "+".join(chain) if chain else "original"


# ---------------------------------------------------------------- task construction

def pass_dirs(root, p):
    base = f"{root}/{p['scene']}/{p['pass']}"
    return {"base": base, "session": f"{base}/session", "colmap": f"{base}/colmap", "metric": f"{base}/metric",
            "decoded": f"{base}/decoded/full", "calib": f"{root}/calib/calibration.json"}


def variant_dir(d, chain):
    return f"{d['base']}/variants/{chain_name(chain)}"


def input_full(d, chain):
    """Full-resolution input of the last step in `chain`: decoded frames or the previous variant's full/."""
    return d["decoded"] if len(chain) == 1 else f"{variant_dir(d, chain[:-1])}/full"


def calib_flag(d):
    return f'$( [ -s {d["calib"]} ] && echo --calibration {d["calib"]} )'


def restore_tasks(root, p, chain, n_frames):
    d, step, out = pass_dirs(root, p), chain[-1], variant_dir(pass_dirs(root, p), chain)
    py, code = f"{root}/envs/py/bin/python", f"{root}/code/pilot"
    key = f"{p['scene']}.{p['pass']}.{chain_name(chain)}"
    common = {"scene": p["scene"], "pass": p["pass"], "chain": chain_name(chain), "after": chain_name(chain[:-1]) if len(chain) > 1 else None}
    if step in ("gopro", "sidd"):
        src = f"--decoded-frames {d['decoded']}" if len(chain) == 1 else f"--input-dir {input_full(d, chain)}"
        cmd = f"{py} -u {code}/deblur_nafnet.py {d['session']} {d['colmap']} {out} --device cuda --checkpoint {step} {src}"
        return [dict(common, id=f"{key}", kind="restore", device="gpu", marker=f"{out}/restoration.json", cmd=cmd)]
    if step == "rltv":
        cmd = (f"{py} -u {code}/deblur_gyro_rltv.py {d['session']} {d['colmap']} {out} --device cuda "
               f"--input-dir {input_full(d, chain)} {calib_flag(d)}")
        return [dict(common, id=f"{key}", kind="restore", device="gpu", marker=f"{out}/restoration.json", cmd=cmd)]
    if step == "bm3d":
        shards = max(1, -(-n_frames // BM3D_FRAMES_PER_SHARD))
        tasks = []
        for i in range(shards):
            cmd = (f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {py} -u {code}/restore_bm3d.py {d['session']} {d['colmap']} {out} "
                   f"--input-dir {input_full(d, chain)} {calib_flag(d)} --shard {i} --shards {shards}")
            tasks.append(dict(common, id=f"{key}.shard{i}", kind="restore", device="cpu",
                              marker=f"{out}/restoration.shard{i}.json", alt_marker=f"{out}/restoration.json", cmd=cmd))
        merge = dict(common, id=f"{key}.merge", kind="merge", device="cpu", marker=f"{out}/restoration.json",
                     cmd=f"{py} -u {code}/restore_bm3d.py {d['session']} {d['colmap']} {out} --merge")
        return tasks + [merge]
    raise ValueError(step)


# A reconstruction waits (up to 60 min) for its restored input instead of failing when it is scheduled first.
WAIT = ("test -z '{need}' || {{ for i in $(seq 360); do test -s '{need}' && break; sleep 10; done; test -s '{need}'; }}")


def recon_tasks(root, p, chain):
    d = pass_dirs(root, p)
    images = f"{d['colmap']}/images" if not chain else f"{variant_dir(d, chain)}/images"
    rdir = f"{d['base']}/recon/{chain_name(chain)}"
    py, gs, code = f"{root}/envs/py/bin/python", f"{root}/envs/gs/bin/activate", f"{root}/code/pilot"
    mvs = f"{root}/envs/openmvs/bin"
    key = f"{p['scene']}.{p['pass']}.{chain_name(chain)}"
    common = {"scene": p["scene"], "pass": p["pass"], "chain": chain_name(chain)}
    need = f"{variant_dir(d, chain)}/restoration.json" if chain else None
    openmvs = (
        f"set -euo pipefail; {WAIT.format(need=need or '')}; "
        f"mkdir {rdir}/openmvs && cd {rdir}/openmvs && mkdir -p colmap_text/sparse && ln -s {images} colmap_text/images && "
        f"{py} -I -c 'import pycolmap,sys; pycolmap.Reconstruction(sys.argv[1]).write_text(sys.argv[2])' {d['metric']}/sparse/0 colmap_text/sparse && "
        f"export PATH={mvs}:$PATH OMP_NUM_THREADS=3 && s=$(date +%s) && "
        f"InterfaceCOLMAP -w . -i colmap_text -o scene.mvs > import.log 2>&1 && "
        f"DensifyPointCloud -w . -i scene.mvs -o scene_dense.mvs --resolution-level 0 --max-threads 3 > densify.log 2>&1 && "
        f"ReconstructMesh -w . -i scene_dense.mvs -o scene_dense_mesh.mvs --max-threads 3 > mesh.log 2>&1 && "
        f"rm -f depth*.dmap && test -s scene_dense_mesh.ply && echo $(( $(date +%s) - s )) > seconds.txt")
    gs3d = (
        f"set -euo pipefail; {WAIT.format(need=need or '')}; "
        f"mkdir -p {rdir}/gs3d_input/sparse && ln -sfn {images} {rdir}/gs3d_input/images && "
        f"ln -sfn {d['metric']}/sparse/0 {rdir}/gs3d_input/sparse/0 && source {gs} && {GS_ENV.format(root=root)} && "
        f"WORK={root}/envs/gsplat_src bash {code}/colab/run_3dgs_gsplat.sh {rdir}/gs3d_input {rdir}/gs3d")
    e2e = (
        f"set -euo pipefail; {WAIT.format(need=need or '')}; "
        f"cd {code} && {py} -u sfm_images.py {d['session']} {images} {d['colmap']}/selected_frames.json {rdir}/e2e/colmap && "
        f"{py} -u scale_reconstruction.py {rdir}/e2e/colmap {rdir}/e2e/metric --marker-side-mm 42 || "
        f"{{ echo 'e2e scale failed (registration or markers); recorded as an outcome'; test -s {rdir}/e2e/colmap/reconstruction.json; }}")
    return [
        dict(common, id=f"{key}.openmvs", kind="openmvs", device="gpu", marker=f"{rdir}/openmvs/scene_dense_mesh.ply", cmd=openmvs),
        dict(common, id=f"{key}.gs3d", kind="gs3d", device="gpu", marker=f"{rdir}/gs3d/timing.json", cmd=gs3d),
        dict(common, id=f"{key}.e2e", kind="e2e", device="cpu", marker=f"{rdir}/e2e/colmap/reconstruction.json", cmd=e2e),
    ]


def prepare_task(root, p):
    d = pass_dirs(root, p)
    py, code = f"{root}/envs/py/bin/python", f"{root}/code/pilot"
    # apt mirrors occasionally stall for hours (group2 T04, Dec 3): bounded attempts instead of one unbounded one.
    cmd = (f"set -euo pipefail; for i in 1 2 3; do command -v ffprobe > /dev/null && break; "
           f"timeout 300 apt-get update -qq && DEBIAN_FRONTEND=noninteractive timeout 900 apt-get install -y -qq ffmpeg > /dev/null "
           f"|| sleep 30; done; command -v ffprobe > /dev/null; "
           f"cd {code} && export MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=4 && "
           f"{{ test -s {d['base']}/check/quality.json || {py} -u check_recording.py {d['session']} {d['base']}/check; }} && "
           f"{{ test -s {d['colmap']}/reconstruction.json || {py} -u reconstruct_pilot.py {d['session']} {d['colmap']}; }} && "
           f"{{ test -s {d['metric']}/scale.json || {py} -u scale_reconstruction.py {d['colmap']} {d['metric']} --marker-side-mm 42; }} && "
           f"{py} -u decode_frames.py {d['session']} {d['colmap']} {d['base']}/decoded")
    return {"id": f"{p['scene']}.{p['pass']}.prepare", "kind": "prepare", "device": "cpu4", "scene": p["scene"],
            "pass": p["pass"], "chain": "original", "marker": f"{d['base']}/decoded/decode.json", "cmd": cmd}


def setup_task(root):
    script = f"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl bzip2 libgl1 libglib2.0-0 libgomp1 > /dev/null
cd {root}/envs
# Restorer / COLMAP env: inherits the image's torch; pycolmap 4.2.1 matches the Mac pipeline.
test -x py/bin/python || python -m venv --system-site-packages py
py/bin/pip install -q "numpy<2.3" opencv-python-headless==4.10.0.84 bm3d==4.0.3 pycolmap==4.2.1 trimesh==4.5.3 scipy matplotlib pillow
py/bin/python -c "import pycolmap, bm3d, cv2, torch; print('py env ok', pycolmap.__version__, torch.__version__, torch.cuda.is_available())"
# OpenMVS 2.4.0 CUDA build from conda-forge (same package family as the Nov 20 box run).
if [ ! -x openmvs/bin/DensifyPointCloud ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/1.5.10 | tar -xj -C /tmp bin/micromamba
  CONDA_OVERRIDE_CUDA=12.1 /tmp/bin/micromamba create -y -q -p {root}/envs/openmvs -c conda-forge "openmvs=2.4.0=cuda12*"
fi
openmvs/bin/DensifyPointCloud --help 2>&1 | head -3 || true
# gsplat env (pycolmap fork + numpy<2 conflict with py env, so it is separate). run_3dgs_gsplat.sh installs into it once.
test -x gs/bin/python || python -m venv --system-site-packages gs
source gs/bin/activate
{GS_ENV.format(root=root)}
mkdir -p /tmp/gs_setup && WORK={root}/envs/gsplat_src bash {root}/code/pilot/colab/run_3dgs_gsplat.sh /nonexistent /tmp/gs_setup/run 2>&1 | tail -5 || true
python -c "import gsplat, fused_ssim, nerfview; print('gs env ok', gsplat.__version__)"
"""
    return {"id": "setup", "kind": "setup", "device": "gpu", "marker": f"{root}/envs/READY",
            "cmd": script + f"touch {root}/envs/READY\n"}


def build(dataset, root):
    passes = dataset["passes"]
    stages = {s: [] for s in ("setup", "prepare", "restore1-gpu", "restore1-cpu", "merge1", "restore2-gpu", "restore2-cpu",
                              "merge2", "recon-gpu", "recon-cpu")}
    stages["setup"].append(setup_task(root))
    for p in passes:
        stages["prepare"].append(prepare_task(root, p))
    for p in passes:
        n = p["n_frames"]
        if p["degraded"]:
            for stage_no, chains in ((1, SINGLES), (2, CASCADES)):
                for chain in chains:
                    for t in restore_tasks(root, p, chain, n):
                        target = f"merge{stage_no}" if t["kind"] == "merge" else f"restore{stage_no}-{t['device']}"
                        stages[target].append(t)
        for chain in [()] + (SINGLES + CASCADES if p["degraded"] else []):
            for t in recon_tasks(root, p, chain):
                stages[f"recon-{t['device']}"].append(t)
    # Originals and singles first, cascades last, so a partial night still yields the core comparison.
    order = {chain_name(c): i for i, c in enumerate([()] + SINGLES + CASCADES)}
    for s in ("recon-gpu", "recon-cpu"):
        stages[s].sort(key=lambda t: (order[t["chain"]], t["scene"], t["pass"], t["kind"]))
    for tasks in stages.values():
        for t in tasks:
            t["run_key"] = {"dataset": DATASET_VERSION, "scene": t.get("scene"), "pass": t.get("pass"),
                            "chain": t.get("chain"), "pose_mode": "end_to_end" if t["kind"] == "e2e" else "fixed",
                            "backend": t["kind"], "config_hash": CONFIG_HASH}
    return stages


# ---------------------------------------------------------------- job manifests

def job_yaml(stage, n_tasks, root, parallelism, gpu, stamp, cpus=1, gpu_kind="generic"):
    name = f"sm-{stage}-{stamp}"[:63]
    # Nautilus admission: limit/request ratio at most 1.2.
    # A100s are a separate namespace quota (8) requested as nvidia.com/a100; the generic pool is nvidia.com/gpu.
    gres = "nvidia.com/a100" if gpu_kind == "a100" else "nvidia.com/gpu"
    resources = ({"requests": {"cpu": "3", "memory": "16Gi", gres: "1", "ephemeral-storage": "10Gi"},
                  "limits": {"cpu": "3", "memory": "19Gi", gres: "1", "ephemeral-storage": "12Gi"}}
                 if gpu else {"requests": {"cpu": str(cpus), "memory": f"{4 * cpus}Gi"},
                              "limits": {"cpu": str(cpus), "memory": f"{int(4.8 * 1024 * cpus)}Mi"}})
    affinity = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [{"matchExpressions":
        ([{"key": "nvidia.com/gpu.product", "operator": "In",
           "values": A100_PRODUCTS if gpu_kind == "a100"
                     else GS_GPU_PRODUCTS if stage.startswith("recon") else GPU_PRODUCTS}] if gpu else []) +
        [{"key": "kubernetes.io/hostname", "operator": "NotIn", "values": BAD_NODES}]}]}}}
    cmd = f"python3 {root}/code/pilot/matrix.py run --root {root} --stage {stage} --index $JOB_COMPLETION_INDEX"
    job = {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": {"app": "sharp-meshes", "owner": "ddw004", "stage": stage}},
        "spec": {
            "completionMode": "Indexed", "completions": n_tasks, "parallelism": min(parallelism, n_tasks),
            "backoffLimitPerIndex": 1, "maxFailedIndexes": n_tasks, "ttlSecondsAfterFinished": 86400,
            "template": {
                "metadata": {"labels": {"app": "sharp-meshes", "owner": "ddw004", "stage": stage}},
                "spec": {
                    "restartPolicy": "Never", "activeDeadlineSeconds": 21600, "automountServiceAccountToken": False,
                    "affinity": affinity,
                    "containers": [{"name": "task", "image": IMAGE, "command": ["bash", "-lc", cmd], "resources": resources,
                                    "volumeMounts": [{"name": "datasets", "mountPath": "/data"},
                                                     {"name": "shm", "mountPath": "/dev/shm"}]}],
                    "volumes": [{"name": "datasets", "persistentVolumeClaim": {"claimName": PVC}},
                                {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "4Gi"}}],
                }}}}
    return name, json.dumps(job, indent=2)  # JSON is valid YAML for kubectl apply


def plan(dataset_json, root, out, parallel_gpu, parallel_cpu, tag=None, only=None, steps=None, gpu_kind="generic", chains=None):
    """tag: suffix for stage names ("prepare-b"), so a new batch never rewrites a running job's task file.
    only: restrict output to these stages."""
    dataset = json.loads(Path(dataset_json).read_text())
    stages = build(dataset, root)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%m%d%H%M")
    manifest = {"dataset_version": DATASET_VERSION, "config": CONFIG, "config_hash": CONFIG_HASH, "root": root,
                "dataset": dataset, "chains": [chain_name(c) for c in [()] + SINGLES + CASCADES],
                "stages": {s: [t["id"] for t in ts] for s, ts in stages.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for base_stage, tasks in stages.items():
        if not tasks or (only and base_stage not in only):
            continue
        if steps:  # keep tasks whose chain uses only these restorers ("original" always passes)
            tasks = [t for t in tasks if t.get("chain") in (None, "original") or set(t["chain"].split("+")) <= set(steps)]
            if not tasks:
                continue
        if chains:  # exact chain names, e.g. original sidd rltv
            tasks = [t for t in tasks if t.get("chain") in chains]
            if not tasks:
                continue
        stage = f"{base_stage}-{tag}" if tag else base_stage
        (out / f"tasks_{stage}.json").write_text(json.dumps(tasks, indent=2) + "\n")
        gpu = base_stage.endswith("gpu") or base_stage == "setup"
        name, text = job_yaml(stage, len(tasks), root, parallel_gpu if gpu else parallel_cpu, gpu, stamp,
                              cpus=4 if base_stage == "prepare" else 1, gpu_kind=gpu_kind)
        (out / f"job_{stage}.yaml").write_text(text + "\n")
        print(f"{stage:13s} {len(tasks):4d} tasks  -> {name}")


# ---------------------------------------------------------------- worker

def run(root, stage, index):
    tasks = json.loads(Path(f"{root}/jobs/tasks_{stage}.json").read_text())
    task = tasks[index]
    status_dir = Path(root) / "status"
    status_dir.mkdir(exist_ok=True)
    status = status_dir / f"{task['id']}.json"
    done = lambda: Path(task["marker"]).exists() or ("alt_marker" in task and Path(task["alt_marker"]).exists())
    if done():
        print(f"{task['id']}: output exists, skipping")
        return 0
    if "recon" in stage and not Path(f"{root}/envs/READY").exists():
        print("environments are not ready (run stage setup first)", file=sys.stderr)
        return 1
    if stage != "setup" and subprocess.run([f"{root}/envs/py/bin/python", "-c", "import pycolmap, bm3d, cv2, torch"],
                                           capture_output=True).returncode != 0:
        print("restorer environment envs/py is not ready (run stage setup first)", file=sys.stderr)
        return 1
    # One runner per task even when the same tasks file is served by two jobs (A100 and generic GPU pools).
    # The holder touches the lock every 60 s; a lock untouched for 5 min belongs to a dead pod and is taken over.
    lock = status_dir / f"{task['id']}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - lock.stat().st_mtime < 300:
            print(f"{task['id']}: running elsewhere ({lock.read_text().strip()}), skipping")
            return 0
        fd = os.open(lock, os.O_WRONLY | os.O_TRUNC)
    os.write(fd, f"{platform.node()} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n".encode())
    os.close(fd)
    # Re-check under the lock: a duplicate pod that saw no output can get the lock just after the first runner
    # finished and released it, then fail on "Refusing to overwrite" and mark a finished task failed.
    if done():
        lock.unlink(missing_ok=True)
        print(f"{task['id']}: output appeared while waiting for the lock, skipping")
        return 0
    stop = threading.Event()
    threading.Thread(target=lambda: [os.utime(lock) for _ in iter(lambda: stop.wait(60), True)], daemon=True).start()
    try:
        return _run_locked(root, stage, task, status_dir, status, done)
    finally:
        stop.set()
        lock.unlink(missing_ok=True)


def _run_locked(root, stage, task, status_dir, status, done):
    record = {"task": task["id"], "run_key": task.get("run_key"), "state": "attempted", "host": platform.node(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cmd": task["cmd"]}
    try:
        record["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        record["gpu"] = None
    status.write_text(json.dumps(record, indent=2) + "\n")
    started = time.time()
    with open(status_dir / f"{task['id']}.log", "a") as log:
        log.write(f"\n=== {record['started']} on {record['host']} ===\n")
        log.flush()
        code = subprocess.run(["bash", "-c", task["cmd"]], stdout=log, stderr=subprocess.STDOUT,
                              env=_thread_env()).returncode
    record.update(seconds=time.time() - started, exit_code=code, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  state="completed" if code == 0 and done() else "failed")
    status.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0 if record["state"] == "completed" else 1


def _thread_env():
    """Default OpenMP/BLAS threads to the pod's CPU limit. OpenMP otherwise sizes itself to the node's cores
    (195 threads under a 3-CPU limit hung Open3D TSDF fusion for 3+ h on Dec 3). A task's own export still wins."""
    env = os.environ.copy()
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        cpus = max(1, int(int(quota) // int(period))) if quota != "max" else os.cpu_count()
    except (OSError, ValueError):
        cpus = os.cpu_count()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, str(cpus))
    return env


def status_summary(root):
    counts, failed = {}, []
    for path in sorted(Path(root, "status").glob("*.json")):
        r = json.loads(path.read_text())
        counts[r["state"]] = counts.get(r["state"], 0) + 1
        if r["state"] == "failed":
            failed.append((r["task"], r.get("exit_code")))
    print(json.dumps({"counts": counts, "failed": failed}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("dataset_json", type=Path)
    p_plan.add_argument("--root", required=True)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--parallel-gpu", type=int, default=8)
    p_plan.add_argument("--parallel-cpu", type=int, default=60)
    p_plan.add_argument("--tag", help="suffix stage names, e.g. b -> prepare-b")
    p_plan.add_argument("--only", nargs="*", help="only these base stages")
    p_plan.add_argument("--chains", nargs="*", help="only these exact chains (original, sidd, bm3d+rltv, ...)")
    p_plan.add_argument("--gpu", choices=["generic", "a100"], default="generic")
    p_plan.add_argument("--steps", nargs="*", help="only chains built from these restorers, e.g. gopro sidd")
    p_run = sub.add_parser("run")
    p_run.add_argument("--root", required=True)
    p_run.add_argument("--stage", required=True)
    p_run.add_argument("--index", type=int, required=True)
    p_status = sub.add_parser("status")
    p_status.add_argument("--root", required=True)
    a = parser.parse_args()
    if a.command == "plan":
        plan(a.dataset_json, a.root, a.out, a.parallel_gpu, a.parallel_cpu, a.tag, a.only, a.steps, a.gpu, a.chains)
    elif a.command == "run":
        sys.exit(run(a.root, a.stage, a.index))
    else:
        status_summary(a.root)
