#!/bin/bash
# Run-1 predictions and scores (PREREG_RUN1.md sections 3-4). CPU only. Run after every run-1 generation is fetched.
set -eu
R=/workspace/participant/halo-assay-investigator/assay_lab
MD=$R/methods_dev; GM=$R/gateA_methods; CP=$R/corpus2_pool/run2; T=$R/methods_train
O=$T/baseline/out/lightning_run1; ON=$T/baseline/out/lightning; W=$T/run1/preds
mkdir -p $W
g2() { [ -s "$1" ] && echo "$1" || true; }   # optional retry-round file
# arm -> per-set gen files: base_on (dev/ext from the Dec 8 baseline run, val new), base_off, tuned1
for arm in off tuned1; do
  for s in dev ext; do
    python3 -I -B $MD/exec_dev.py base $s $O/lightning_${arm}_${s}_p1__gen.jsonl $(g2 $O/lightning_${arm}_${s}_p2__gen.jsonl) $W/${arm}_$s > /dev/null
  done
done
for s in dev ext; do mkdir -p $W/on_$s; cp $ON/preds_$s/preds_base_*.jsonl $W/on_$s/; done
for arm in off on tuned1; do
  python3 -I -B $R/corpus2_pool/exec_c2.py base $CP/inputs_val.jsonl $O/lightning_${arm}_val_p1__gen.jsonl $(g2 $O/lightning_${arm}_val_p2__gen.jsonl) $W/${arm}_val > /dev/null
done
python3 -I -B $GM/exec_methods.py base $GM/inputs_methods.jsonl $O/lightning_off_methods_p1__gen.jsonl $(g2 $O/lightning_off_methods_p2__gen.jsonl) $W/off_methods > /dev/null   # test: scored later, after the owner's review
# dev+ext concatenation per arm and task
for arm in off on tuned1; do for t in direct extract; do cat $W/${arm}_dev/preds_base_$t.jsonl $W/${arm}_ext/preds_base_$t.jsonl > $W/${arm}_devext_$t.jsonl; done; done
A=""; for arm in off on tuned1; do for t in direct extract; do A="$A --arm ${arm}_$t=$W/${arm}_val/preds_base_$t.jsonl"; done; done
python3 -I -B $T/run1/score_run1.py val $T/run1/SCORE_VAL.json $A --pair tuned1_extract,off_extract --pair tuned1_extract,on_extract --pair tuned1_direct,off_direct --pair tuned1_direct,on_direct
A=""; for arm in off on tuned1; do for t in direct extract; do A="$A --arm ${arm}_$t=$W/${arm}_devext_$t.jsonl"; done; done
python3 -I -B $T/run1/score_run1.py devext $T/run1/SCORE_DEVEXT.json $A --pair tuned1_extract,off_extract --pair tuned1_extract,on_extract --pair tuned1_direct,off_direct --pair tuned1_direct,on_direct
# the official dev scorer, as for the Dec 8 baselines (teacher preds copied in)
for arm in off tuned1; do
  for s in dev ext; do cp $MD/preds_$s/preds_nem_*.jsonl $MD/preds_$s/exec_nem.json $W/${arm}_$s/; done
  python3 -I -B $MD/score_dev.py dryrun $W/${arm}_dev $T/run1/SCORE_DEV_${arm}.json $W/${arm}_ext > /dev/null
done
echo "scores: run1/SCORE_VAL.json run1/SCORE_DEVEXT.json run1/SCORE_DEV_{off,tuned1}.json"
