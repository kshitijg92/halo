#!/bin/bash
# Run rebuild.sh inside a bubblewrap sandbox (adapted from assay_lab/v3/rerun_check/sandbox.sh): no network, the root read-only,
# only system dirs, this portable copy, the inputs bundle and the Python install visible (read-only), the --out dir the only writable
# path, /tmp a fresh tmpfs, and no home directory mounted. Before the rebuild starts, the sandbox checks that /home is absent and that
# a TCP connect fails; otherwise it stops.
# Usage: bash tools/sandbox_rebuild.sh --python PATH --inputs DIR --out DIR [--target v3t|v3|v4] [--stages ...] [--upstream-cache DIR]
#                                       [--jm-root DIR]
# Needs bwrap (bubblewrap). Same exit code as rebuild.sh.
set -euo pipefail
PORT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
PY="" INPUTS="" OUT="" EXTRA_RO=() PASS=()
while [ $# -gt 0 ]; do
  case $1 in
    --python) PY=$2; shift 2 ;;
    --inputs) INPUTS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --upstream-cache|--jm-root) d=$(readlink -f "$2"); [ -e "$d" ] || { echo "no such path: $2" >&2; exit 2; }
                                 EXTRA_RO+=("$d"); PASS+=("$1" "$d"); shift 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done
[ -n "$PY" ] && [ -n "$INPUTS" ] && [ -n "$OUT" ] || { echo "usage: sandbox_rebuild.sh --python PATH --inputs DIR --out DIR [...]" >&2; exit 2; }
command -v bwrap >/dev/null || { echo "bwrap not found" >&2; exit 2; }
INPUTS=$(cd "$INPUTS" && pwd -P)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd -P)
[ -z "$(ls -A "$OUT")" ] || { echo "refusing: --out $OUT is not empty" >&2; exit 2; }
PYABS=$(cd "$(dirname "$PY")" && pwd -P)/$(basename "$PY")
mapfile -t PREFIXES < <("$PYABS" -I -B -c 'import sys; print(sys.prefix); print(sys.base_prefix)' | sort -u)
for p in "$PORT" "$INPUTS" "$OUT" "${PREFIXES[@]}" ${EXTRA_RO[@]+"${EXTRA_RO[@]}"}; do
  case "${p,,}" in *final*|*sealed*) echo "refusing $p" >&2; exit 3 ;; esac
done
ARGS=(--unshare-net --unshare-ipc --unshare-pid --unshare-uts --die-with-parent --new-session
      --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/sbin /sbin
      --ro-bind /etc /etc --proc /proc --dev /dev --tmpfs /tmp)
for p in "${PREFIXES[@]}" "$PORT" "$INPUTS" ${EXTRA_RO[@]+"${EXTRA_RO[@]}"}; do ARGS+=(--ro-bind "$p" "$p"); done
ARGS+=(--bind "$OUT" "$OUT" --remount-ro /
       --clearenv --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME "$OUT/home" --setenv LANG C.UTF-8
       --setenv TZ "${TZ:-America/Los_Angeles}" --chdir "$OUT")
PRELUDE='
set -e
if [ -e /home ]; then echo "sandbox check: /home is visible -> stop"; exit 90; fi
echo "sandbox check: /home not visible ($(ls / | tr "\n" " "))"
"$0" -I -B -c "
import socket, sys
try:
    socket.create_connection((\"1.1.1.1\", 443), timeout=3); print(\"sandbox check: network REACHABLE -> stop\"); sys.exit(91)
except OSError as e:
    print(\"sandbox check: no network (\" + type(e).__name__ + \": \" + str(e) + \")\")
"
shift
exec bash "$@"
'
exec bwrap "${ARGS[@]}" bash -c "$PRELUDE" "$PYABS" _ "$PORT/rebuild.sh" --python "$PYABS" --inputs "$INPUTS" --out "$OUT" ${PASS[@]+"${PASS[@]}"}
