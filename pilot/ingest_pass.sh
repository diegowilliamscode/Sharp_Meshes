#!/usr/bin/env bash
# Archive one Sensor Recorder export and upload it to the Nautilus PVC.
# Usage: pilot/ingest_pass.sh <export folder> <scene> <pass>
#   - writes SHA256SUMS of every file in the export,
#   - moves the export (same disk: a rename, no extra space) to data/raw/<scene>/<pass>/<folder name>/,
#   - streams the files to $ROOT/<scene>/<pass>/session/ through the sharp-meshes-sync pod and
#     re-checks the hashes there.
set -euo pipefail
SRC=$1; SCENE=$2; PASS=$3
ROOT=${ROOT:-/data/sharp_meshes/heldout_20261202}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST="$HERE/data/raw/$SCENE/$PASS"
K=(kubectl --context nautilus -n ucsdarclab exec -i sharp-meshes-sync --)
NAME=$(basename "$SRC")
[ -f "$SRC/wide.mp4" ] && [ -f "$SRC/wide_info.csv" ] || { echo "$SRC is not a Sensor Recorder export" >&2; exit 1; }
[ -e "$DEST" ] && { echo "Refusing to overwrite $DEST" >&2; exit 1; }
"${K[@]}" test ! -e "$ROOT/$SCENE/$PASS/session" || { echo "Refusing to overwrite $ROOT/$SCENE/$PASS/session" >&2; exit 1; }
(cd "$SRC" && find . -type f ! -name .DS_Store ! -name SHA256SUMS | sort | xargs shasum -a 256) > "/tmp/sha_$$"
mkdir -p "$DEST"
mv "$SRC" "$DEST/$NAME"
mv "/tmp/sha_$$" "$DEST/SHA256SUMS"
"${K[@]}" mkdir -p "$ROOT/$SCENE/$PASS/session"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$DEST/$NAME" . | "${K[@]}" tar -xf - -C "$ROOT/$SCENE/$PASS/session"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$DEST" SHA256SUMS | "${K[@]}" tar -xf - -C "$ROOT/$SCENE/$PASS"
"${K[@]}" bash -c "cd '$ROOT/$SCENE/$PASS/session' && sha256sum -c --quiet ../SHA256SUMS" && echo "ingested $NAME -> $SCENE/$PASS (local $DEST, remote $ROOT/$SCENE/$PASS/session, hashes verified)"
