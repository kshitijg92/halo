#!/bin/bash
# Runs unattended after handback: waits for all three JM containers to exit, stops the spend guard, then fetches outputs and runs the
# pre-registered CPU steps (re-scoring, validity, analysis) and a final spend reading. It never launches or stops Modal apps.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
PY=/workspace/participant/agentenv-posttraining-lab/.venv/bin/python
alldone() { for s in 20261202 20261203 20261204; do grep -a -q '^EXIT' logs/jm_s$s.log 2>/dev/null || return 1; done; return 0; }
until alldone; do sleep 30; done
sleep 30; touch guard_jm.stop
./fetch_jm.sh > logs/finish_jm.log 2>&1
./fetch.sh >> logs/finish_jm.log 2>&1
python3 -I -B verify_jm.py > results_jm/verify_stdout.json 2>> logs/finish_jm.log
python3 -I -B verify_modal.py > /dev/null 2>> logs/finish_jm.log
$PY -I -B validity_jm.py > results_jm/validity.md 2>> logs/finish_jm.log
$PY -I -B ../eval/jm/analyze_jm.py > /dev/null 2>> logs/finish_jm.log
python3 spend_jm.py "FINAL after all JM containers exited" >> logs/finish_jm.log 2>&1
python3 spend_table_jm.py > results_jm/spend_table.md 2>> logs/finish_jm.log
python3 plog.py jm finished "all JM containers exited; outputs fetched; verify_jm/verify_modal/validity_jm/analyze_jm run by finish_jm.sh; see results_jm/analysis.md, validity.md, verify.json, spend_table.md" >> logs/finish_jm.log 2>&1
echo "FINISH_DONE $(date '+%H:%M:%S')" >> logs/finish_jm.log
