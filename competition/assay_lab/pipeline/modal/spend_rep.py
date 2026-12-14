"""Spend estimate for the Dec-4 daytime sub-cap: growth repair batch (apps assay-lab-rep-*, records rep_*) plus the C-seed addition
(apps assay-lab-jc-*, records jc_*). Other lanes (e.g. assay-rl-*) and Stage 1 apps are excluded.
estimate = max(Modal billing report for those apps, finished containers + running containers), at H100 $3.95/h + 4 CPU + 32 GiB
= $4.395/h per GPU container, + 90 s cold-start allowance per container (finished or running). Appends a row to SPEND_LOG_REPAIR.md.
--guard: if estimate + one poll interval (75 s) of burn for the running containers >= $9.00, stop every running assay-lab-rep-* and
assay-lab-jc-* app (hard stop) and print HARD_STOP. Launching stops at $8.50 (checked by the launcher, not here). Usage: python3 spend_rep.py [--guard] [note]"""
import json, subprocess, sys, time, datetime, tempfile, glob, os
RATE = 3.95 + 4 * 0.0473 + 32 * 0.008
HERE = os.path.dirname(os.path.abspath(__file__))
PREFIXES, HARD, POLL_S = ("assay-lab-rep", "assay-lab-jc"), 9.00, 75
guard = "--guard" in sys.argv
note = " ".join(a for a in sys.argv[1:] if a != "--guard")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


bill = {}
try:
    for r in json.loads(sh("modal billing report --for today --json --show-resources 2>/dev/null")):
        if str(r.get("description", "")).startswith(PREFIXES):
            bill[r["description"]] = bill.get(r["description"], 0) + float(r["cost"])
except Exception as e:  # noqa: BLE001
    print("billing report failed", e)
tmp = tempfile.mkdtemp()
sh(f"modal volume get assay-lab-dec04 spend {tmp}/ --force 2>/dev/null")
recs = [json.load(open(f)) for pat in ("gpu_rep_*.json", "gpu_jc_*.json") for f in glob.glob(f"{tmp}/spend/{pat}")]
done_s = sum(r["wall_s"] + 90 for r in recs)
running = []
try:
    apps = json.loads(sh("modal app list --json 2>/dev/null"))
    for a in apps:
        d = a.get("description", ""); st = a.get("state", ""); tasks = int(a.get("tasks", 0) or 0)
        if d.startswith(PREFIXES) and tasks > 0 and "stopped" not in st:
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
with open(f"{HERE}/SPEND_LOG_REPAIR.md", "a") as f:
    f.write(row + "\n")
ahead = est + len(running) * RATE * POLL_S / 3600
if guard and ahead >= HARD:
    for d, app_id, _ in running:
        sh(f"modal app stop {app_id}")
    print("HARD_STOP", est, [d for d, _, _ in running], flush=True)
    with open(f"{HERE}/progress.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "phase": "repair_spend",
                            "status": "hard_stop", "detail": f"estimate ${est:.2f} (+burn ahead ${ahead:.2f}) >= ${HARD}; stopped {[d for d, _, _ in running]}"}) + "\n")
