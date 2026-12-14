#!/bin/bash
# SCALE-1 teacher round on one work dir (PLAN_SCALE1.md S1 / S2): attempt 1 (skipped if already done), the single retry round for
# unreadable replies (corpus2_pool/build_prompts2.py p2, unchanged), predictions (exec_c2.py nem, unchanged) and labels
# (teacher_labels.py, unchanged). Bash only. Every Nebius call goes through nebius/scale1_nebius_modal.py::gen (PREREG hash check,
# reasoning guard, ledger hard stop).
# Usage: teacher_round.sh WORKDIR TAG STOP_USD [MAX_INFLIGHT] [RPM]     e.g. teacher_round.sh work_s1 s1 6   |   work_neb neb 90 24 120
set -u
S=/workspace/participant/halo-assay-investigator/assay_lab/scale1; C=/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool
W=$S/${1:?workdir}; TAG=${2:?tag}; STOP=${3:?stop usd}; MI=${4:-24}; RPM=${5:-120}
PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
say() { echo "[teacher_round $TAG $(TZ=America/Los_Angeles date '+%H:%M:%S')] $*"; }
gen() {  # $1 prompts, $2 label
  ( cd $S/nebius && $PY -I -B -m modal run scale1_nebius_modal.py::gen --prompts "$1" --label "$2" --out "$W/fetched_nem" \
      --stop-usd "$STOP" --run-id "scale1_$TAG" --max-inflight "$MI" --rpm "$RPM" ) 2>&1 | grep -E "^chunk|SUMMARY|GUARD|Error|error" | cut -c1-400
  [ -e "$W/fetched_nem/${2}__gen.done" ] || { say "${2} did not complete"; exit 7; }
}
( cd $S && sha256sum -c --quiet PREREG_SCALE1.sha256 ) || { say "PREREG_SCALE1.sha256 does not verify"; exit 3; }
mkdir -p $W/fetched_nem
P1=${TAG}_nem_p1; P2=${TAG}_nem_p2
if [ -e "$W/fetched_nem/${P1}__gen.done" ]; then say "attempt 1 already done"; else say "attempt 1: $(wc -l < $W/prompts_nem_p1.jsonl) records"; gen $W/prompts_nem_p1.jsonl $P1; fi
python3 -I -B $C/build_prompts2.py p2 $W/prompts_nem_p1.jsonl $W/fetched_nem/${P1}__gen.jsonl $W/prompts_nem_p2.jsonl $W/P2.sha256 2>&1 | tail -1
G2=
if [ -s $W/prompts_nem_p2.jsonl ]; then
  say "retry round: $(wc -l < $W/prompts_nem_p2.jsonl) records"; gen $W/prompts_nem_p2.jsonl $P2; G2=$W/fetched_nem/${P2}__gen.jsonl
fi
python3 -I -B $C/exec_c2.py nem $W/inputs_all.jsonl $W/fetched_nem/${P1}__gen.jsonl $G2 $W/preds_nem 2>&1 | tail -2
python3 -I -B $C/teacher_labels.py $W 2>&1 | tail -12
sha256sum $W/fetched_nem/*__gen.jsonl $W/teacher_labels.jsonl >> $S/HASHLOG.txt
say "round done"
