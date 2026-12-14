"""Spend estimate and guard for the REGRESS lane: apps whose description starts with 'assay-lab-regress-' ONLY (never assay-lab-jmr-*,
assay-lab-jm-* or any other lane). estimate = max(Modal billing report for those apps since 2026-12-04 UTC (hourly, full hours only, so it
lags), finished GPU containers from /rvol/spend records + running regress apps' elapsed time) at $4.395/h per H100 container (H100 $3.95
+ 4 CPU + 32 GiB) + 90 s per container. CPU-only apps (image builds, IFEval checker) appear in the billing figure only.
--guard: if estimate + 75 s of burn for running regress apps >= $3.00, stop every running assay-lab-regress-* app and print HARD_STOP.
Without --guard, appends one row to assay_lab/regress/SPEND.md (guard polls print only; a HARD_STOP is always appended). Usage: python3 spend_regress.py [--guard] [note]"""
import datetime
import glob
import json
import subprocess
import sys
import tempfile
import time

PREFIX, HARD, POLL_S = "assay-lab-regress-", 3.00, 75
RATE = 3.95 + 4 * 0.0473 + 32 * 0.008
LOG = "/workspace/participant/halo-assay-investigator/assay_lab/regress/SPEND.md"
guard = "--guard" in sys.argv
note = " ".join(a for a in sys.argv[1:] if a != "--guard")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


bill = {}
try:
    for r in json.loads(sh("modal billing report --start 2026-12-04 -r h --json 2>/dev/null") or "[]"):
        if str(r.get("description", "")).startswith(PREFIX):
            bill[r["description"]] = bill.get(r["description"], 0) + float(r["cost"])
except Exception as e:  # noqa: BLE001
    print("billing report failed", e)
tmp = tempfile.mkdtemp()
sh(f"modal volume get assay-lab-regress spend {tmp}/ --force 2>/dev/null")
recs = [json.load(open(f)) for f in glob.glob(f"{tmp}/spend/gpu_*.json")]
done_s = sum(r["wall_s"] + 90 for r in recs)
running = []
try:
    for a in json.loads(sh("modal app list --json 2>/dev/null") or "[]"):
        d, st, tasks = a.get("description", ""), a.get("state", ""), int(a.get("tasks", 0) or 0)
        if d.startswith(PREFIX) and tasks > 0 and "stopped" not in st:
            running.append((d, a.get("app_id"), a.get("created_at", "")))
except Exception as e:  # noqa: BLE001
    print("app list failed", e)
now, run_s = time.time(), 0
for d, _, created in running:
    try:
        t = datetime.datetime.fromisoformat(created).timestamp()
    except Exception:  # noqa: BLE001
        t = now - 1200
    run_s += max(0, now - t) + 90
wall = (done_s + run_s) / 3600 * RATE
billed = sum(bill.values())
est = max(billed, wall)
row = (f"| {datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | {len(recs)} finished, {done_s / 3600:.3f} h | {len(running)} running, "
       f"{run_s / 3600:.3f} h | ${wall:.2f} | ${billed:.2f} | **${est:.2f}** | {note} |")
print(row, flush=True)
print(json.dumps({"billed_by_app": bill}), flush=True)
if not guard:
    with open(LOG, "a") as f:
        f.write(row + "\n")
ahead = est + len(running) * RATE * POLL_S / 3600
if guard and ahead >= HARD:
    for d, app_id, _ in running:
        assert d.startswith(PREFIX)
        sh(f"modal app stop {app_id}")
    print("HARD_STOP", est, [d for d, _, _ in running], flush=True)
    with open(LOG, "a") as f:
        f.write(f"| {datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | HARD_STOP | stopped {[d for d, _, _ in running]} | | | ${est:.2f} | |\n")
