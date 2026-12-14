#!/bin/bash
# Runs after launch: waits for all three JM-R containers to exit, stops the spend guard, fetches outputs and runs the pre-registered
# CPU steps (coordinator re-score, validity, analysis) and a final spend reading. Never launches Modal apps; stops none except via
# the guard. Run under systemd-run --user.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
J=../jmr
PY=/workspace/participant/agentenv-posttraining-lab/.venv/bin/python
alldone() { for s in 20261202 20261203 20261204; do grep -a -q '^EXIT' $J/logs/jmr_s$s.log 2>/dev/null || return 1; done; return 0; }
until alldone; do sleep 30; done
sleep 30; touch $J/guard_jmr.stop
./fetch_jmr.sh > $J/logs/finish_jmr.log 2>&1
python3 -I -B $J/verify_jmr_coordinator.py > /dev/null 2>> $J/logs/finish_jmr.log
$PY -I -B $J/validity_jmr.py > /dev/null 2>> $J/logs/finish_jmr.log
$PY -I -B $J/analyze_jmr.py > /dev/null 2>> $J/logs/finish_jmr.log
python3 -I -B spend_jmr.py "FINAL after all JM-R containers exited" >> $J/logs/finish_jmr.log 2>&1
python3 -I -B spend_table_jmr.py > $J/results/spend_table.md 2>> $J/logs/finish_jmr.log
python3 -I -B $J/plog.py jmr finished "all JM-R containers exited; outputs fetched; verify/validity/analysis run by finish_jmr.sh" >> $J/logs/finish_jmr.log 2>&1
echo "FINISH_DONE $(date '+%H:%M:%S')" >> $J/logs/finish_jmr.log
