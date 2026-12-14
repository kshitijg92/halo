#!/usr/bin/env bash
# D6 held-out CP plates (approved by the user): CPJUMP1 A549 compound plates at 24 h, density 100 (BR00116991-994), plus their
# Bleaching-batch re-imagings A and B (same physical plates, imaged again). Same profile level and source as the existing CPJUMP1 plates
# (profiles/<batch>/<barcode>/<barcode>_augmented.csv.gz at the pinned revision). Each file's sha256 is checked against its Git LFS pointer.
# Usage: bash download_d6.sh <empty_dest_dir>
set -euo pipefail
DEST="$1"
REPO=carpenter-singh-lab/2024_Chandrasekaran_NatureMethods
REV=0d64eabc8ca665b2c75a49a03bcdbd97924b1385
UA="generic-client"
mkdir -p "$DEST"
fetch() {  # batch barcode
  local b="$1" p="$2" rel="profiles/$1/$2/$2_augmented.csv.gz"
  local ptr; ptr=$(curl -sSfL -m 60 -A "$UA" "https://raw.githubusercontent.com/$REPO/$REV/$rel")
  local oid; oid=$(printf '%s\n' "$ptr" | sed -n 's/^oid sha256:\([0-9a-f]\{64\}\)$/\1/p')
  local size; size=$(printf '%s\n' "$ptr" | sed -n 's/^size \([0-9]*\)$/\1/p')
  local url="https://media.githubusercontent.com/media/$REPO/$REV/$rel"
  mkdir -p "$DEST/$b"
  curl -sSfL -m 600 -A "$UA" -o "$DEST/$b/$p.csv.gz" "$url"
  local got; got=$(sha256sum "$DEST/$b/$p.csv.gz" | cut -d' ' -f1)
  local n; n=$(stat -c %s "$DEST/$b/$p.csv.gz")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$b" "$p" "$url" "$got" "$oid" "$n" "$size"
}
for p in BR00116991 BR00116992 BR00116993 BR00116994; do fetch 2020_11_04_CPJUMP1 "$p"; done
for p in BR00116991 BR00116992 BR00116993 BR00116994; do for s in A B; do fetch 2020_12_08_CPJUMP1_Bleaching "$p$s"; done; done
