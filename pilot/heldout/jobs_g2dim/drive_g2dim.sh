#!/usr/bin/env bash
# Group 2 dim pass (dim_8ms_1600, ingested Dec 3): restorers + reconstructions mirroring Group 1's dim pass.
#   wait for prepare (decode.json) -> plan with the real frame count ->
#   A: restore1-gpu-g2d(+-g) gopro/sidd/rltv, restore1-cpu-g2d (BM3D shards), recon-*-g2d (original, gopro, sidd, rltv)
#   B: after all BM3D shards: merge1-g2d, then recon-*-g2db (bm3d chain)
# A100 jobs have a generic-pool twin ("-g") serving the same tasks; matrix.py's status lock runs each task once.
# Run from this folder: ./drive_g2dim.sh 2>&1 | tee -a drive_g2dim.log
set -uo pipefail
cd "$(dirname "$0")"
HERE=$(pwd); TOP=$(cd ../../.. && pwd)
R=/data/sharp_meshes/heldout_20261202
P=group2/dim_8ms_1600
KC=(kubectl --context nautilus -n ucsdarclab)
k() { "${KC[@]}" exec -i sharp-meshes-sync -- "$@"; }
log() { echo "$(date '+%F %T') $*"; }
wait_file() { local i; for i in $(seq 360); do k test -s "$1" && return 0; sleep 60; done; log "gave up waiting for $1"; return 1; }
twin() {  # twin <a100 job yaml> <template -g yaml> <parallelism>: generic-pool copy using the template's pool and resources
  "$TOP/.venv/bin/python" - "$1" "$2" "$3" <<'EOF'
import json, sys
a, t, par = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
stage, old = a["metadata"]["labels"]["stage"], t["metadata"]["labels"]["stage"]
s = json.dumps(t).replace(f"--stage {old} ", f"--stage {stage}-g ").replace(f'"stage": "{old}"', f'"stage": "{stage}-g"')
j = json.loads(s)
j["metadata"]["name"] = a["metadata"]["name"] + "-g"
j["spec"].update(completions=a["spec"]["completions"], maxFailedIndexes=a["spec"]["completions"], parallelism=par)
out = sys.argv[1].replace(".yaml", "-g.yaml"); open(out, "w").write(json.dumps(j, indent=2) + "\n"); print(out)
EOF
}
upload() { for f in "$@"; do COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$(dirname "$f")" "$(basename "$f")" | k tar -xf - -C $R/jobs; done; }
submit() { for f in "$@"; do "${KC[@]}" create -f "$f" && log "submitted $f"; done; }

wait_file $R/$P/decoded/decode.json || exit 1
N=$(k python3 -c "import json;print(json.load(open('$R/$P/colmap/reconstruction.json'))['selected_frames'])")
log "prepared; $N selected frames"
"$TOP/.venv/bin/python" - "$TOP/pilot/heldout/dataset.json" "$N" <<'EOF'
import json, sys
p, n = sys.argv[1], int(sys.argv[2]); d = json.load(open(p))
for x in d["passes"]:
    if x["scene"] == "group2" and x["pass"] == "dim_8ms_1600": x["n_frames"] = n
open(p, "w").write(json.dumps(d, indent=2) + "\n")
d["passes"] = [x for x in d["passes"] if x["scene"] == "group2" and x["pass"] == "dim_8ms_1600"]
open("ds_g2dim.json", "w").write(json.dumps(d, indent=2) + "\n")
EOF
M=("$TOP/.venv/bin/python" "$TOP/pilot/matrix.py" plan ds_g2dim.json --root $R --gpu a100 --parallel-gpu 3)
"${M[@]}" --out "$HERE/a" --tag g2d --only restore1-gpu restore1-cpu merge1 --chains gopro sidd rltv bm3d
"${M[@]}" --out "$HERE/a2" --tag g2d --only recon-gpu recon-cpu --chains original gopro sidd rltv
"${M[@]}" --out "$HERE/b" --tag g2db --only recon-gpu recon-cpu --chains bm3d
G2=$TOP/pilot/heldout/jobs_g2
twin a/job_restore1-gpu-g2d.yaml $G2/job_restore1-gpu-g2-g.yaml 3
twin a2/job_recon-gpu-g2d.yaml $G2/job_recon-gpu-g2o-g.yaml 4
twin b/job_recon-gpu-g2db.yaml $G2/job_recon-gpu-g2o-g.yaml 2
for f in a/tasks_*.json a2/tasks_*.json b/tasks_*.json; do upload "$f"; done
for s in restore1-gpu-g2d recon-gpu-g2d recon-gpu-g2db; do k cp -n $R/jobs/tasks_$s.json $R/jobs/tasks_$s-g.json; done
submit a/job_restore1-gpu-g2d.yaml a/job_restore1-gpu-g2d-g.yaml a/job_restore1-cpu-g2d.yaml \
       a2/job_recon-gpu-g2d.yaml a2/job_recon-gpu-g2d-g.yaml a2/job_recon-cpu-g2d.yaml
SHARDS=$("$TOP/.venv/bin/python" -c "import json;print(len(json.load(open('a/tasks_restore1-cpu-g2d.json'))))")
for i in $(seq 480); do
  n=$(k bash -c "ls $R/$P/variants/bm3d/restoration.shard*.json 2>/dev/null | wc -l" | tr -d ' ')
  log "BM3D shards: $n/$SHARDS"; [ "${n:-0}" -ge "$SHARDS" ] && break; sleep 120
done
submit a/job_merge1-g2d.yaml
wait_file $R/$P/variants/bm3d/restoration.json && submit b/job_recon-gpu-g2db.yaml b/job_recon-gpu-g2db-g.yaml b/job_recon-cpu-g2db.yaml
log "all Group 2 dim phases submitted"
