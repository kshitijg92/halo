#!/bin/bash
# V3 train-data stages (portable). Called by rebuild.sh; runs with cwd = <work>/assay_lab/v3 and ONE Python ($PY).
# Usage: PY=<python> LOGS=<dir> EXP=<expected.sha256> bash stages.sh [stage ...]
#   stages: growth cp v2 kill rerender render tokens mix rehearsal   (default: all, in this order; 'mix' ends V3, 'rehearsal' makes V3T)
#   optional: v4 (after rehearsal; needs EXP_V4=<expected_v4.sha256>): ../v4/build/stage_v4.sh, V4's frozen stage runner, unchanged
#   optional: jmcheck (needs JM_ROOT)
# Each stage is timed with `date`; its outputs are checked against EXP (the Dec 4 pins). The run stops at the first nonzero exit or
# mismatch. Logs: $LOGS/<stage>.log; timings: $LOGS/timings.tsv (stage, rc, seconds, start, end, command); checks: $LOGS/checks.txt.
set -uo pipefail
: "${PY:?PY (python) not set}" "${LOGS:?LOGS not set}" "${EXP:?EXP not set}"

run() {  # run <stage> <cmd...>
  local st=$1; shift
  local t0 t1 h0 h1 rc ms
  h0=$(date); t0=$(date +%s%N)
  echo "=== $h0 $*" >> "$LOGS/$st.log"
  "$@" >> "$LOGS/$st.log" 2>&1
  rc=$?
  t1=$(date +%s%N); h1=$(date)
  ms=$(( (t1 - t0) / 1000000 ))
  printf '%s\t%s\t%d.%03d\t%s\t%s\t%s\n' "$st" "$rc" $((ms / 1000)) $((ms % 1000)) "$h0" "$h1" "$*" >> "$LOGS/timings.tsv"
  return $rc
}

check() {  # check <stage> <file relative to assay_lab/v3>...
  local st=$1; shift
  local bad=0 f want got
  for f in "$@"; do
    want=$(awk -v f="$f" '$2 == f {print $1}' "$EXP")
    got=$(sha256sum "$f" 2>/dev/null | cut -c1-64)
    if [ -z "$want" ]; then echo "UNPINNED $st $f $got" >> "$LOGS/checks.txt"
    elif [ "$want" = "$got" ]; then echo "MATCH $st $f $got" >> "$LOGS/checks.txt"
    else echo "MISMATCH $st $f got=${got:-missing} want=$want" >> "$LOGS/checks.txt"; bad=1; fi
  done
  return $bad
}

P=("$PY" -I -B)
stage() {
  case $1 in
    growth) run growth "${P[@]}" growth/gen.py --split train --out growth/train.jsonl &&
            check growth growth/train.jsonl strings/registry.d/growth.jsonl ;;
    cp)     run cp "${P[@]}" cp/gen.py --split train --out cp/train.jsonl &&
            check cp cp/train.jsonl cp/work/data/items_v3tr.jsonl cp/work/data/outputs_v3tr.json strings/registry.d/cp.jsonl ;;
    v2)     run v2 "${P[@]}" v2/gen.py --split train --out v2/train.jsonl && check v2 v2/train.jsonl ;;
    kill)   run kill "${P[@]}" kill/gen.py --split train --out kill/train.jsonl && check kill kill/train.jsonl ;;
    rerender)
            run rerender_growth "${P[@]}" wording/rerender.py --mode train --in growth/train.jsonl \
                --out wording/rendered/growth_train.jsonl --eval-retry wording/eval_retry.json &&
            run rerender_cp "${P[@]}" wording/rerender.py --mode train --in cp/train.jsonl \
                --out wording/rendered/cp_train.jsonl --eval-retry wording/eval_retry.json &&
            run rerender_v2 "${P[@]}" wording/rerender.py --mode train --in v2/train.jsonl \
                --out wording/rendered/v2_train.jsonl --eval-retry wording/eval_retry.json --also public.prompt &&
            run rerender_kill "${P[@]}" wording/rerender.py --mode train --in kill/train.jsonl \
                --out wording/rendered/kill_train.jsonl --eval-retry wording/eval_retry.json \
                --also 'public.prompt,strings_render[].slots.claim' &&
            check rerender wording/rendered/growth_train.jsonl wording/rendered/cp_train.jsonl \
                wording/rendered/v2_train.jsonl wording/rendered/kill_train.jsonl ;;
    render) run render "${P[@]}" train/render_sft.py --in growth=wording/rendered/growth_train.jsonl \
                --in cp=wording/rendered/cp_train.jsonl --in v2=wording/rendered/v2_train.jsonl \
                --in kill=wording/rendered/kill_train.jsonl --out-dir train/rows &&
            check render train/rows/growth_train.jsonl train/rows/cp_train.jsonl train/rows/v2_train.jsonl train/rows/kill_train.jsonl ;;
    tokens) run tokens "${P[@]}" train/tokens.py && check tokens train/TOKENS.json ;;
    mix)    run mix "${P[@]}" train/mix_v3.py && check mix train/v3_sft.jsonl train/v3_sft.jsonl.meta.jsonl ;;
    jmcheck) run jmcheck "${P[@]}" train/jm_check.py --jm-root "${JM_ROOT:?JM_ROOT not set}" ;;
    rehearsal)  # V3T: V3's rows (byte-identical, V3 order) + the cached tool-use rehearsal rows at seeded positions (seed 20261202);
                # mix_v3t.py asserts that deleting the rehearsal lines gives back v3_sft.jsonl and recounts every row's Halo tokens
            run rehearsal "${P[@]}" tooluse_fix/mix_v3t.py &&
            check rehearsal tooluse_fix/v3t_sft.jsonl tooluse_fix/v3t_sft.jsonl.meta.jsonl tooluse_fix/V3T_SFT_MANIFEST.json ;;
    v4)  # V4 (added Dec 6 2026): assay_lab/v4/build/stage_v4.sh (unchanged copy; sub-steps v4_killgen, v4_rerender, v4_build, each timed
         # in $LOGS/v4.log; it also checks its own 7 pins); then the 7 outputs are checked against EXP_V4 (paths ../v4/data/...)
            run v4 bash ../v4/build/stage_v4.sh ../.. &&
            EXP="${EXP_V4:?EXP_V4 not set}" check v4 ../v4/data/kill_extra_raw.jsonl ../v4/data/kill_extra_raw.jsonl.meta.json \
                ../v4/data/kill_extra_train.jsonl ../v4/data/v4_sft.jsonl ../v4/data/v4_sft.jsonl.meta.jsonl \
                ../v4/data/V4_SFT_MANIFEST.json ../v4/data/V4_DROPPED.json ;;
    *) echo "unknown stage $1" >&2; return 2 ;;
  esac
}

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(growth cp v2 kill rerender render tokens mix rehearsal)
echo "start $(date) stages=${STAGES[*]}" >> "$LOGS/timings.tsv"
for s in "${STAGES[@]}"; do
  stage "$s" || { echo "STOP at $s (nonzero exit or mismatch) $(date)" >> "$LOGS/timings.tsv"; exit 1; }
done
echo "done $(date)" >> "$LOGS/timings.tsv"
