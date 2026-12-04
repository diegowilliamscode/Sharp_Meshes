"""Make a generic-GPU twin of an A100 Indexed Job so the same tasks run on whichever pool has room.

python pilot/twin_job.py JOB_YAML OUT_YAML --parallelism N
The twin serves tasks_<stage>-g.json (a copy of tasks_<stage>.json, made on the PVC); matrix.py run's per-task lock
keeps the two jobs from running the same task twice.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from matrix import GPU_PRODUCTS

p = argparse.ArgumentParser()
p.add_argument("job", type=Path); p.add_argument("out", type=Path); p.add_argument("--parallelism", type=int, default=6)
a = p.parse_args()
job = json.loads(a.job.read_text())
stage = job["metadata"]["labels"]["stage"]
twin = stage + "-g"
s = json.dumps(job).replace(f"--stage {stage} ", f"--stage {twin} ").replace(f'"stage": "{stage}"', f'"stage": "{twin}"')
s = s.replace('"nvidia.com/a100"', '"nvidia.com/gpu"')
job = json.loads(s)
job["metadata"]["name"] += "-g"
job["spec"]["parallelism"] = a.parallelism
for term in job["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]:
    for e in term["matchExpressions"]:
        if e["key"] == "nvidia.com/gpu.product":
            e["values"] = GPU_PRODUCTS
a.out.write_text(json.dumps(job, indent=2) + "\n")
print(job["metadata"]["name"], twin)
