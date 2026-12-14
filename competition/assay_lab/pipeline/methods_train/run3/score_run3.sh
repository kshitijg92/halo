#!/bin/bash
# Run-3 predictions and scores (PREREG_RUN3.md section 4). CPU only. Refuses to score while any retry round is incomplete.
set -eu
R=/workspace/participant/halo-assay-investigator/assay_lab
MD=$R/methods_dev; CP=$R/corpus2_pool/run2; T=$R/methods_train
O=$T/baseline/out/lightning_run1; W1=$T/run1/preds; W2=$T/run2/preds; W=$T/run3/preds
mkdir -p $W
nl() { [ -s "$1" ] && wc -l < "$1" || echo 0; }
for s in dev ext val; do
  pr=$(nl $O/prompts_r3_${s}_p2.jsonl); g1=$(nl $O/lightning_r3_${s}_p1__gen.jsonl); g2=$(nl $O/lightning_r3_${s}_p2__gen.jsonl)
  [ "$g1" -gt 0 ] || { echo "REFUSE: no first-pass generations for $s"; exit 7; }
  [ "$pr" -eq "$g2" ] || { echo "REFUSE: $s retry prompts $pr vs retry generations $g2"; exit 8; }
done
g2() { [ -s "$1" ] && echo "$1" || true; }
for s in dev ext; do
  python3 -I -B $MD/exec_dev.py base $s $O/lightning_r3_${s}_p1__gen.jsonl $(g2 $O/lightning_r3_${s}_p2__gen.jsonl) $W/r3_$s > /dev/null
done
python3 -I -B $R/corpus2_pool/exec_c2.py base $CP/inputs_val.jsonl $O/lightning_r3_val_p1__gen.jsonl $(g2 $O/lightning_r3_val_p2__gen.jsonl) $W/r3_val > /dev/null
for t in direct extract; do cat $W/r3_dev/preds_base_$t.jsonl $W/r3_ext/preds_base_$t.jsonl > $W/r3_devext_$t.jsonl; done
for set in val devext; do
  A=()
  for arm in off on tuned1; do for t in direct extract; do
    if [ $set = val ]; then f=$W1/${arm}_val/preds_base_$t.jsonl; else f=$W1/${arm}_devext_$t.jsonl; fi; A+=(--arm "${arm}_$t=$f"); done; done
  for t in direct extract; do
    if [ $set = val ]; then f=$W2/r2b_val/preds_base_$t.jsonl; else f=$W2/r2b_devext_$t.jsonl; fi; A+=(--arm "r2b_$t=$f")
    if [ $set = val ]; then f=$W/r3_val/preds_base_$t.jsonl; else f=$W/r3_devext_$t.jsonl; fi; A+=(--arm "r3_$t=$f"); done
  python3 -I -B $T/run1/score_run1.py $set $T/run3/SCORE_${set^^}.json "${A[@]}" \
    --pair r3_extract,on_extract --pair r3_extract,r2b_extract --pair r3_extract,off_extract --pair r3_extract,tuned1_extract \
    --pair r3_direct,on_direct
done
python3 -I -B - $W1 $W2 $W <<'PY'
import json, sys
w1, w2, w = sys.argv[1:4]
for arm, d in (("on", w1), ("r2b", w2), ("r3", w)):
    rows = [json.loads(l) for l in open(f"{d}/{arm}_val/preds_base_extract.jsonl")]
    nt = [r["new_tokens"] for r in rows if isinstance(r.get("new_tokens"), (int, float))]
    print(f"{arm:5s} mean new tokens (val extract) {sum(nt) / len(nt):8.0f}  n={len(nt)}")
PY
echo "scores: run3/SCORE_VAL.json run3/SCORE_DEVEXT.json"
