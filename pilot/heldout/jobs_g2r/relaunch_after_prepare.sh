#!/usr/bin/env bash
# Relaunch the Group 2 4ms_400_long reconstructions once its resumed prepare (jobs_g2p) has written decode.json.
# (The first launch on Dec 4 05:53 PST was premature: the prepare had died during matching; those jobs were deleted.)
set -uo pipefail
cd "$(dirname "$0")"
KC=(kubectl --context nautilus -n ucsdarclab); R=/data/sharp_meshes/heldout_20261202
log() { echo "$(date '+%F %T') $*"; }
for i in $(seq 360); do
  "${KC[@]}" exec sharp-meshes-sync -- test -s $R/group2/4ms_400_long/decoded/decode.json && break; sleep 60
done
"${KC[@]}" exec sharp-meshes-sync -- test -s $R/group2/4ms_400_long/decoded/decode.json || { log "gave up"; exit 1; }
for f in job_*.yaml; do "${KC[@]}" create -f "$f" && log "submitted $f"; done
