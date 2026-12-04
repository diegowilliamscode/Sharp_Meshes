#!/usr/bin/env bash
# Fallback for jobs_g2/drive_g2.sh phase C: if that driver gives up waiting for the 119 BM3D shards (its 8 h budget
# ends ~07:34 PST Dec 4), keep waiting here and submit the same jobs (kubectl apply, so no duplicates if it did submit).
set -uo pipefail
cd "$(dirname "$0")/../jobs_g2"
KC=(kubectl --context nautilus -n ucsdarclab); R=/data/sharp_meshes/heldout_20261202
log() { echo "$(date '+%F %T') $*"; }
until grep -q "all Group 2 phases submitted\|BM3D shards: gave up" drive_g2.log; do sleep 120; done
grep -q "all Group 2 phases submitted" drive_g2.log && { log "drive_g2 submitted phase C itself"; exit 0; }
for i in $(seq 360); do
  n=$("${KC[@]}" exec sharp-meshes-sync -- bash -c "ls $R/group2/{T04,T08,T30}/variants/bm3d/restoration.shard*.json 2>/dev/null | wc -l" | tr -d ' ')
  log "BM3D shards: $n/119"; [ "${n:-0}" -ge 119 ] && break; sleep 120
done
for f in job_merge1-g2.yaml job_recon-gpu-g2b.yaml job_recon-gpu-g2b-g.yaml job_recon-cpu-g2b.yaml; do "${KC[@]}" apply -f "$f" && log "submitted $f"; done
