#!/bin/bash
# Run-2 predictions and scores (PREREG_RUN2.md section 4). CPU only; run after every run-2 generation (and retry) is fetched.
set -eu
R=/workspace/participant/halo-assay-investigator/assay_lab
MD=$R/methods_dev; CP=$R/corpus2_pool/run2; T=$R/methods_train
O=$T/baseline/out/lightning_run1; W1=$T/run1/preds; W=$T/run2/preds
mkdir -p $W
g2() { [ -s "$1" ] && echo "$1" || true; }
for arm in tuned1g r2a r2b; do
  for s in dev ext; do
    python3 -I -B $MD/exec_dev.py base $s $O/lightning_${arm}_${s}_p1__gen.jsonl $(g2 $O/lightning_${arm}_${s}_p2__gen.jsonl) $W/${arm}_$s > /dev/null
  done
  python3 -I -B $R/corpus2_pool/exec_c2.py base $CP/inputs_val.jsonl $O/lightning_${arm}_val_p1__gen.jsonl $(g2 $O/lightning_${arm}_val_p2__gen.jsonl) $W/${arm}_val > /dev/null
  for t in direct extract; do cat $W/${arm}_dev/preds_base_$t.jsonl $W/${arm}_ext/preds_base_$t.jsonl > $W/${arm}_devext_$t.jsonl; done
done
for set in val devext; do
  A=""
  for arm in off on tuned1; do for t in direct extract; do
    if [ $set = val ]; then f=$W1/${arm}_val/preds_base_$t.jsonl; else f=$W1/${arm}_devext_$t.jsonl; fi; A="$A --arm ${arm}_$t=$f"; done; done
  for arm in tuned1g r2a r2b; do for t in direct extract; do
    if [ $set = val ]; then f=$W/${arm}_val/preds_base_$t.jsonl; else f=$W/${arm}_devext_$t.jsonl; fi; A="$A --arm ${arm}_$t=$f"; done; done
  python3 -I -B $T/run1/score_run1.py $set $T/run2/SCORE_${set^^}.json $A \
    --pair r2a_extract,tuned1g_extract --pair r2b_extract,on_extract --pair tuned1g_extract,tuned1_extract \
    --pair r2a_extract,off_extract --pair r2b_extract,off_extract --pair r2b_direct,on_direct --pair r2b_extract,tuned1_extract
done
# mean new tokens per extract reply on val (attempt used)
python3 -I -B - $W1 $W <<'PY'
import json, sys
w1, w = sys.argv[1], sys.argv[2]
for arm, d in (("off", w1), ("on", w1), ("tuned1", w1), ("tuned1g", w), ("r2a", w), ("r2b", w)):
    rows = [json.loads(l) for l in open(f"{d}/{arm}_val/preds_base_extract.jsonl")]
    nt = [r["new_tokens"] for r in rows if isinstance(r.get("new_tokens"), (int, float))]
    print(f"{arm:8s} mean new tokens (val extract) {sum(nt) / len(nt):8.0f}  n={len(nt)}")
PY
echo "scores: run2/SCORE_VAL.json run2/SCORE_DEVEXT.json"
