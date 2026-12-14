#!/bin/bash
# Download the V3 inputs that are fetched from their public source instead of shipped in the bundle (needs network; run BEFORE
# rebuild.sh, which itself never uses the network).
#
# Usage: bash fetch_inputs.sh --inputs <inputs_bundle dir> [--upstream-raw <dir>]
#   --inputs DIR        downloads every row of DIR/FETCH.tsv into DIR/files/<path> (the Qwen3-8B tokenizer at a pinned Hub revision,
#                       the two public growth tables at pinned GitHub commits). Files already present with the right sha256 are kept.
#   --upstream-raw DIR  also downloads the raw Cell Painting profiles of tools/upstream_cp_raw.tsv into DIR/<path>, for the optional
#                       upstream stage (rebuild.sh --upstream-cache DIR). About 87 MB.
# Every file is written to a temporary name, checked against its sha256, and only then moved into place; a mismatch stops the run.
# Needs: bash, curl, sha256sum.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
INPUTS="" RAW=""
while [ $# -gt 0 ]; do
  case $1 in
    --inputs) INPUTS=$2; shift 2 ;;
    --upstream-raw) RAW=$2; shift 2 ;;
    -h|--help) sed -n 2,12p "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$INPUTS" ] || [ -n "$RAW" ] || { echo "usage: fetch_inputs.sh --inputs <dir> [--upstream-raw <dir>]" >&2; exit 2; }

fetch_list() {  # fetch_list <tsv: path sha256 url> <destination root>
  local list=$1 dest=$2 n=0 path sha url tmp got
  while IFS=$'\t' read -r path sha url _; do
    case "$path" in ''|'#'*) continue ;; esac
    case "$path" in /*|*..*) echo "refusing unsafe path $path" >&2; exit 3 ;; esac
    if [ -f "$dest/$path" ] && [ "$(sha256sum "$dest/$path" | cut -c1-64)" = "$sha" ]; then n=$((n + 1)); continue; fi
    mkdir -p "$(dirname "$dest/$path")"
    tmp="$dest/$path.part"
    curl -fsSL --retry 3 --max-time 900 -A "v3-portable-rebuild" -o "$tmp" "$url"
    got=$(sha256sum "$tmp" | cut -c1-64)
    if [ "$got" != "$sha" ]; then rm -f "$tmp"; echo "sha256 mismatch for $path: got $got want $sha ($url)" >&2; exit 4; fi
    mv "$tmp" "$dest/$path"
    n=$((n + 1))
  done < "$list"
  echo "ok: $n files in $dest ($(date))"
}

if [ -n "$INPUTS" ]; then
  [ -f "$INPUTS/FETCH.tsv" ] || { echo "no FETCH.tsv in $INPUTS" >&2; exit 2; }
  fetch_list "$INPUTS/FETCH.tsv" "$INPUTS/files"
fi
if [ -n "$RAW" ]; then
  mkdir -p "$RAW"
  fetch_list "$HERE/tools/upstream_cp_raw.tsv" "$RAW"
fi
