#!/usr/bin/env bash
# Submit the Group 2 job phases in order once each phase's inputs exist on the PVC (run from this folder).
#   A (after prepare-g2 of T04/T08/T30):      restore1-gpu-g2(+-g), restore1-cpu-g2 (BM3D shards), recon-*-g2o (original)
#   B (after the 9 GPU singles):  restore2-gpu-g2c(+-g) (T08 sidd+rltv, rltv+sidd), recon-*-g2s, recon-*-g2c
#   C (after the 119 BM3D shards): merge1-g2, recon-*-g2b
# Recon tasks wait up to 60 min for their restored input, so they go out together with the step that makes it.
# Readiness is checked by marker files, not job state: a duplicate (A100 / generic) job can finish early by
# skipping tasks that are running in the other pool.
set -uo pipefail
cd "$(dirname "$0")"
R=/data/sharp_meshes/heldout_20261202
KC=(kubectl --context nautilus -n ucsdarclab)
k() { "${KC[@]}" exec -i sharp-meshes-sync -- "$@"; }
log() { echo "$(date '+%F %T') $*"; }
submit() { for f in "$@"; do "${KC[@]}" apply -f "$f" && log "submitted $f"; done; }
count() { k bash -c "ls $1 2>/dev/null | wc -l" | tr -d ' '; }
wait_for() {  # wait_for <n> <globs> <label>: until n markers exist, or 8 h pass (then go on; missing inputs fail fast)
  local n i; for i in $(seq 240); do
    n=$(count "$2"); log "$3: $n/$1"
    [ "${n:-0}" -ge "$1" ] && return 0
    sleep 120
  done
  log "$3: gave up waiting at $n/$1"
}
# Only T04/T08/T30 feed the later phases; the 245-frame reference pass may take hours longer and blocks nothing.
wait_for 3 "$R/group2/{T04,T08,T30}/decoded/decode.json" "decoded core passes"
submit job_restore1-gpu-g2.yaml job_restore1-gpu-g2-g.yaml job_restore1-cpu-g2.yaml \
       job_recon-gpu-g2o.yaml job_recon-gpu-g2o-g.yaml job_recon-cpu-g2o.yaml

wait_for 9 "$R/group2/T0{4,8}/variants/{gopro,sidd,rltv}/restoration.json $R/group2/T30/variants/{gopro,sidd,rltv}/restoration.json" "GPU singles"
submit job_restore2-gpu-g2c.yaml job_restore2-gpu-g2c-g.yaml \
       job_recon-gpu-g2s.yaml job_recon-gpu-g2s-g.yaml job_recon-cpu-g2s.yaml \
       job_recon-gpu-g2c.yaml job_recon-gpu-g2c-g.yaml job_recon-cpu-g2c.yaml

wait_for 119 "$R/group2/{T04,T08,T30}/variants/bm3d/restoration.shard*.json" "BM3D shards"
submit job_merge1-g2.yaml job_recon-gpu-g2b.yaml job_recon-gpu-g2b-g.yaml job_recon-cpu-g2b.yaml
log "all Group 2 phases submitted"
