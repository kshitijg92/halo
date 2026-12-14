#!/bin/bash
# V3T / V3 (/ V4) training-data rebuild, portable entry point. Default target V3T (the shipped model's data): regenerates
# assay_lab/v3/train/v3_sft.jsonl (V3) and then assay_lab/v3/tooluse_fix/v3t_sft.jsonl (V3 + the cached tool-use rehearsal rows) from the
# published inputs, and checks every intermediate and both final files against the pins in expected.sha256
# (v3_sft.jsonl = V3_SFT_MANIFEST.json sha256 9eccdd1e...; v3t_sft.jsonl = V3T_SFT_MANIFEST.json sha256 437ab428...). No network.
#
# Usage: bash rebuild.sh --inputs <inputs_bundle dir> --out <new dir> [options]
#   --inputs DIR          the inputs bundle (SHA256SUMS, FETCH.tsv, files/); run fetch_inputs.sh --inputs DIR once before (network)
#   --out DIR             new or empty directory: work tree (DIR/work), logs (DIR/logs), report (DIR/REBUILD_REPORT.txt)
#   --python PATH         Python 3.11 with exactly the packages of requirements.txt (default: python3 on PATH)
#   --target v3t|v3|v4    v3t (default): all stages incl. 'rehearsal', 20 pins; v3: stop after 'mix', the 18 V3 pins;
#                         v4: all stages then 'v4' (assay_lab/v4/data/v4_sft.jsonl), 27 pins (20 + the 7 of expected_v4.sha256)
#   --stages "S1 S2 ..."  subset of: growth cp v2 kill rerender render tokens mix rehearsal v4 (default: set by --target, in that order)
#   --upstream-cache DIR  optional upstream stage: rebuild the CP train cache from the raw profiles in DIR
#                         (fetch_inputs.sh --upstream-raw DIR) and require it to equal the bundled cache byte for byte
#   --jm-root DIR         optional JM-era check after the chain (train/jm_check.py) on the JM files under DIR (see README)
#   --allow-env-mismatch  run even if the Python or package versions differ from requirements.txt (result then unverified)
# Exit 0 only if every pinned output matches.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
INPUTS="" OUT="" PY=$(command -v python3 || true) STAGES="" UPRAW="" JMROOT="" ALLOW=0 TARGET=v3t
while [ $# -gt 0 ]; do
  case $1 in
    --inputs) INPUTS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    --upstream-cache) UPRAW=$2; shift 2 ;;
    --jm-root) JMROOT=$2; shift 2 ;;
    --allow-env-mismatch) ALLOW=1; shift ;;
    --target) TARGET=$2; shift 2 ;;
    -h|--help) sed -n 2,18p "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$TARGET" in v3t|v3|v4) ;; *) echo "--target must be v3t, v3 or v4" >&2; exit 2 ;; esac
[ -n "$INPUTS" ] && [ -n "$OUT" ] || { echo "usage: rebuild.sh --inputs <dir> --out <dir> [--python PATH]" >&2; exit 2; }
[ -n "$PY" ] && [ -x "$PY" ] || { echo "no usable python (--python PATH)" >&2; exit 2; }
for t in sha256sum awk date cp find sort comm; do command -v $t >/dev/null || { echo "missing tool: $t" >&2; exit 2; }; done
INPUTS=$(cd "$INPUTS" && pwd -P)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd -P)
[ -z "$(ls -A "$OUT")" ] || { echo "refusing: --out $OUT is not empty" >&2; exit 2; }
# The builders refuse paths that contain 'final' or 'sealed' (V3 path guard, render_sft.py, sources.py no_final): check up front.
for p in "$HERE" "$INPUTS" "$OUT" ${UPRAW:+"$UPRAW"} ${JMROOT:+"$JMROOT"}; do
  case "${p,,}" in *final*|*sealed*|*screen2025[678]*) echo "refusing path with 'final'/'sealed' in it (the V3 guards deny it): $p" >&2; exit 2 ;; esac
done
WORK=$OUT/work LOGS=$OUT/logs REPORT=$OUT/REBUILD_REPORT.txt
mkdir -p "$WORK" "$LOGS" "$OUT/home"
T0=$(date +%s%N)
say() { echo "$*" | tee -a "$REPORT"; }
say "V3 portable rebuild  start $(date)"
say "portable: $HERE"; say "inputs:   $INPUTS"; say "out:      $OUT"

# ---- 1. Python environment: one interpreter, exact pins ----
envrep=$("$PY" -I -B - "$HERE/requirements.txt" <<'EOF'
import importlib.metadata as md, platform, sys
want = {}
for ln in open(sys.argv[1]):
    ln = ln.split("#")[0].strip()
    if "==" in ln:
        n, v = ln.split("==")
        want[n.strip().lower().replace("_", "-")] = v.strip()
bad = []
for n, v in want.items():
    try:
        got = md.version(n)
    except md.PackageNotFoundError:
        got = None
    if got != v:
        bad.append(f"{n}: have {got}, want {v}")
if sys.version_info[:2] != (3, 11):
    bad.append(f"python {platform.python_version()}, want 3.11 (verified on 3.11.14)")
print(f"python {platform.python_version()} ({sys.executable}); {len(want)} pinned packages; mismatches: {len(bad)}")
for b in bad:
    print("  MISMATCH " + b)
sys.exit(1 if bad else 0)
EOF
) && envok=1 || envok=0
say "$envrep"
if [ $envok = 0 ] && [ $ALLOW = 0 ]; then say "STOP: Python environment differs from requirements.txt (see README; --allow-env-mismatch to run anyway)"; exit 3; fi

# ---- 2. inputs and code integrity ----
(cd "$INPUTS" && sha256sum -c --quiet SHA256SUMS) || { say "STOP: inputs_bundle/SHA256SUMS check failed"; exit 4; }
missing=0
while IFS=$'\t' read -r path sha url _; do
  case "$path" in ''|'#'*) continue ;; esac
  if [ ! -f "$INPUTS/files/$path" ]; then say "missing fetched input files/$path (run: bash fetch_inputs.sh --inputs $INPUTS)"; missing=1
  elif [ "$(sha256sum "$INPUTS/files/$path" | cut -c1-64)" != "$sha" ]; then say "sha256 mismatch: files/$path"; missing=1; fi
done < "$INPUTS/FETCH.tsv"
[ $missing = 0 ] || { say "STOP: fetched inputs missing or wrong"; exit 4; }
"$PY" -I -B - "$HERE" <<'EOF' || { say "STOP: portable code differs from CODE_MAP.json"; exit 4; }
import hashlib, json, sys
from pathlib import Path
h = Path(sys.argv[1]); m = json.loads((h / "CODE_MAP.json").read_text())["files"]
import os  # keys are relative to code/assay_lab/v3; the V4 stage's files are '../v4/build/<file>' (added Dec 6 2026)
bad = [r for r, v in m.items() if hashlib.sha256((h / "code/assay_lab/v3" / r).read_bytes()).hexdigest() != v["portable_sha256"]]
extra = sorted(os.path.relpath(p, h / "code/assay_lab/v3") for p in (h / "code").rglob("*") if p.is_file()
               and os.path.relpath(p, h / "code/assay_lab/v3") not in m)
print(f"code: {len(m)} files checked against CODE_MAP.json; mismatches {bad}; unlisted {extra}")
sys.exit(1 if bad or extra else 0)
EOF
say "inputs: $(grep -c . "$INPUTS/SHA256SUMS") bundled files OK, $(grep -vc '^#' "$INPUTS/FETCH.tsv") fetched files OK; code OK"

# ---- 3. work tree = code + inputs (disjoint), no outputs present ----
clash=$(comm -12 <(cd "$HERE/code" && find . -type f | sort) <(cd "$INPUTS/files" && find . -type f | sort))
[ -z "$clash" ] || { say "STOP: code and inputs overlap: $clash"; exit 5; }
cp -R "$HERE/code/." "$WORK/"
cp -R "$INPUTS/files/." "$WORK/"
chmod -R u+rwX "$WORK"
V3W=$WORK/assay_lab/v3
for f in growth/train.jsonl cp/train.jsonl v2/train.jsonl kill/train.jsonl cp/work wording/rendered train/rows train/TOKENS.json \
         train/v3_sft.jsonl train/v3_sft.jsonl.meta.jsonl train/V3_SFT_MANIFEST.json tooluse_fix/v3t_sft.jsonl \
         tooluse_fix/v3t_sft.jsonl.meta.jsonl tooluse_fix/V3T_SFT_MANIFEST.json sealed ../v4/data ../v4/logs; do
  [ ! -e "$V3W/$f" ] || { say "STOP: output already present in the work tree: $f"; exit 5; }
done
T1=$(date +%s%N)
say "work tree: $(find "$WORK" -type f | wc -l) files, $(du -sh "$WORK" | cut -f1)  (staging $(( (T1 - T0) / 1000000 )) ms)"

ENVV=(env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$OUT/home" LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ="${TZ:-America/Los_Angeles}"
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$OUT/home/hf" TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
      PY="$PY" LOGS="$LOGS" EXP="$HERE/expected.sha256" EXP_V4="$HERE/expected_v4.sha256")

# ---- 4. optional upstream stage: CP train cache from the raw CellProfiler profiles ----
if [ -n "$UPRAW" ]; then
  u0=$(date +%s%N)
  (cd "$WORK" && "${ENVV[@]}" "$PY" -I -B "$HERE/tools/make_cache_train.py" --raw "$UPRAW" --out-stem "$OUT/upstream/cache_train" \
     --compare-stem "$V3W/../cellpainting/data/cache_train" > "$LOGS/upstream_cache.log" 2>&1) && urc=0 || urc=$?
  u1=$(date +%s%N)
  printf 'upstream_cache\t%s\t%d.%03d\n' "$urc" $(( (u1 - u0) / 1000000000 )) $(( (u1 - u0) / 1000000 % 1000 )) >> "$LOGS/timings.tsv"
  say "upstream cache: rc=$urc $(( (u1 - u0) / 1000000 )) ms; $(tail -1 "$LOGS/upstream_cache.log")"
  [ $urc = 0 ] || { say "STOP: the upstream cache differs from the bundled cache (or failed)"; exit 6; }
fi

# ---- 5. the chain ----
DEFAULT_STAGES="growth cp v2 kill rerender render tokens mix"; [ "$TARGET" != v3 ] && DEFAULT_STAGES="$DEFAULT_STAGES rehearsal"
[ "$TARGET" = v4 ] && DEFAULT_STAGES="$DEFAULT_STAGES v4"
read -r -a ST <<< "${STAGES:-$DEFAULT_STAGES}"
say "target: $TARGET; stages: ${ST[*]}"
(cd "$V3W" && "${ENVV[@]}" bash "$HERE/tools/stages.sh" "${ST[@]}") && rc=0 || rc=$?
T2=$(date +%s%N)

# ---- 6. optional JM-era check (not part of v3_sft.jsonl) ----
jrc=skipped
if [ -n "$JMROOT" ] && [ $rc = 0 ]; then
  (cd "$V3W" && "${ENVV[@]}" JM_ROOT="$(cd "$JMROOT" && pwd -P)" bash "$HERE/tools/stages.sh" jmcheck) && jrc=0 || jrc=$?
fi

# ---- 7. report ----
say "--- per-stage seconds (date-timed) ---"
awk -F'\t' 'NF >= 3 && $1 !~ /^(start|done|STOP)/ {printf "%-16s rc=%s %8s s\n", $1, $2, $3}' "$LOGS/timings.tsv" | tee -a "$REPORT"
say "--- checks against expected.sha256 ---"
[ -f "$LOGS/checks.txt" ] && tee -a "$REPORT" < "$LOGS/checks.txt"
n_match=$(grep -c '^MATCH' "$LOGS/checks.txt" 2>/dev/null || true)
n_bad=$(grep -c '^MISMATCH' "$LOGS/checks.txt" 2>/dev/null || true)
if [ "$TARGET" = v3t ]; then n_pin=$(grep -c '^[0-9a-f]\{64\}  ' "$HERE/expected.sha256")
elif [ "$TARGET" = v4 ]; then n_pin=$(( $(grep -c '^[0-9a-f]\{64\}  ' "$HERE/expected.sha256") + $(grep -c '^[0-9a-f]\{64\}  ' "$HERE/expected_v4.sha256") ))
else n_pin=$(grep '^[0-9a-f]\{64\}  ' "$HERE/expected.sha256" | grep -vc '  tooluse_fix/'); fi
final_ok=1
for pair in "train/v3_sft.jsonl V3_SFT_MANIFEST.json" "tooluse_fix/v3t_sft.jsonl V3T_SFT_MANIFEST.json" "../v4/data/v4_sft.jsonl V4_SFT_MANIFEST.json"; do
  set -- $pair
  [ "$TARGET" = v3 ] && [ "$1" = tooluse_fix/v3t_sft.jsonl ] && continue
  [ "$TARGET" != v4 ] && [ "$1" = ../v4/data/v4_sft.jsonl ] && continue
  want=$(cat "$HERE/expected.sha256" "$HERE/expected_v4.sha256" | awk -v f="$1" '$2 == f {print $1}')
  got=$( [ -f "$V3W/$1" ] && sha256sum "$V3W/$1" | cut -c1-64 || echo missing)
  say "$(basename "$1") sha256 $got  ($2: $want)  $( [ "$got" = "$want" ] && echo BYTE-IDENTICAL || echo DIFFERENT)"
  [ "$got" = "$want" ] || final_ok=0
done
say "target $TARGET: chain rc=$rc; pinned outputs matched: ${n_match:-0}/$n_pin; mismatches: ${n_bad:-0}; JM check: $jrc"
say "time: staging $(( (T1 - T0) / 1000000 )) ms, chain $(( (T2 - T1) / 1000000 )) ms, total $(( ($(date +%s%N) - T0) / 1000000 )) ms"
say "V3 portable rebuild  end $(date)"
[ $rc = 0 ] && [ "${n_match:-0}" = "$n_pin" ] && [ $final_ok = 1 ] && { [ "$jrc" = skipped ] || [ "$jrc" = 0 ]; }
