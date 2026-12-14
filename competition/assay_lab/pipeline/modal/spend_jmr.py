"""Spend estimate and guard for the JM-R batch (apps assay-lab-jmr-*, container records gpu_jmr_*). Same method as spend_jm.py.
Other lanes and earlier batches (assay-lab-jm-* without the r, assay-rl-*, nosy-parker-*, ...) are excluded and never touched.
estimate = max(Modal billing report for assay-lab-jmr-* apps, finished + running containers at $4.395/h per H100 container + 90 s each).
--guard: if estimate + 75 s of burn for running containers >= $8.50 (this lane's cap), stop every running assay-lab-jmr-* app and print
HARD_STOP. Launch rule (checked by the launcher before seeds 2 and 3): estimate < $1.50 at that time (only seed 1 can have run by then).
Log rows go to assay_lab/jmr/SPEND_LOG_JMR.md; a hard stop is also written to assay_lab/jmr/progress.jsonl.
Usage: python3 spend_jmr.py [--guard] [note]"""
import json, subprocess, sys, time, datetime, tempfile, glob, os  # noqa: E401
RATE = 3.95 + 4 * 0.0473 + 32 * 0.008
J = "/workspace/participant/halo-assay-investigator/assay_lab/jmr"
PREFIX, HARD, POLL_S = "assay-lab-jmr", 8.50, 75
guard = "--guard" in sys.argv
note = " ".join(a for a in sys.argv[1:] if a != "--guard")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def mine(desc):
    return str(desc).startswith(PREFIX)


bill = {}
try:
    for r in json.loads(sh("modal billing report --for today --json --show-resources 2>/dev/null")):
        if mine(r.get("description", "")):
            bill[r["description"]] = bill.get(r["description"], 0) + float(r["cost"])
except Exception as e:  # noqa: BLE001
    print("billing report failed", e)
tmp = tempfile.mkdtemp()
sh(f"modal volume get assay-lab-dec04 spend {tmp}/ --force 2>/dev/null")
recs = [json.load(open(f)) for f in glob.glob(f"{tmp}/spend/gpu_jmr_*.json")]
done_s = sum(r["wall_s"] + 90 for r in recs)
running = []
try:
    for a in json.loads(sh("modal app list --json 2>/dev/null")):
        d = a.get("description", ""); st = a.get("state", ""); tasks = int(a.get("tasks", 0) or 0)
        if mine(d) and tasks > 0 and "stopped" not in st:
            running.append((d, a.get("app_id"), a.get("created_at", "")))
except Exception as e:  # noqa: BLE001
    print("app list failed", e)
now = time.time(); run_s = 0
for d, _, created in running:
    try:
        t = datetime.datetime.fromisoformat(created).timestamp()
    except Exception:  # noqa: BLE001
        t = now - 1200
    run_s += max(0, now - t) + 90
fin_run = (done_s + run_s) / 3600 * RATE
billed = sum(bill.values())
est = max(billed, fin_run)
row = (f"| {datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | {len(recs)} finished, {done_s/3600:.3f} h | {len(running)} running, {run_s/3600:.3f} h | "
       f"${fin_run:.2f} | ${billed:.2f} | **${est:.2f}** | {note} |")
print(row, flush=True)
print(json.dumps({"estimate": round(est, 4), "running": len(running)}), flush=True)
with open(f"{J}/SPEND_LOG_JMR.md", "a") as f:
    f.write(row + "\n")
ahead = est + len(running) * RATE * POLL_S / 3600
if guard and ahead >= HARD:
    for d, app_id, _ in running:
        sh(f"modal app stop {app_id}")
    print("HARD_STOP", est, [d for d, _, _ in running], flush=True)
    with open(f"{J}/progress.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "phase": "jmr_spend",
                            "status": "hard_stop", "detail": f"estimate ${est:.2f} (+burn ahead ${ahead:.2f}) >= ${HARD}; stopped {[d for d, _, _ in running]}"}) + "\n")
