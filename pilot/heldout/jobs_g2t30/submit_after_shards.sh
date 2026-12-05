#!/usr/bin/env bash
# Submit the T30 bm3d merge and recons once T30 shards 2 and 21 exist (each wait step 2 min, give up after 4 h).
set -uo pipefail; cd "$(dirname "$0")"
R=/data/sharp_meshes/heldout_20261202; KC=(kubectl --context nautilus -n ucsdarclab)
for i in $(seq 120); do
  n=$("${KC[@]}" exec sharp-meshes-sync -- bash -c "ls $R/group2/T30/variants/bm3d/restoration.shard{2,21}.json 2>/dev/null | wc -l" | tr -d ' ')
  echo "$(date '+%F %T') T30 shards 2,21: $n/2"; [ "${n:-0}" -ge 2 ] && break; sleep 120
done
for f in job_merge1-g2t30.yaml job_recon-gpu-g2t30.yaml job_recon-gpu-g2t30-g.yaml job_recon-cpu-g2t30.yaml; do "${KC[@]}" apply -f "$f"; done
echo "$(date '+%F %T') submitted T30 merge and recons"
