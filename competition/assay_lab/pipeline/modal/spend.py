"""Spend estimate for assay-lab-* apps. (1) Modal billing report (today UTC, per app, metered; lags); (2) per-container wall seconds from
/vol/spend records (finished containers) plus elapsed time of still-running apps, at H100 $3.95/h + 4 CPU ($0.0473/core/h) + 32 GiB
($0.008/GiB/h) = $4.395/h, + 90 s cold-start allowance per GPU container. Appends a snapshot row to SPEND_LOG.md. Usage: python3 spend.py [note]"""
import json, subprocess, sys, time, datetime, tempfile, glob, os
RATE = 3.95 + 4 * 0.0473 + 32 * 0.008  # $/h per GPU container
HERE = os.path.dirname(os.path.abspath(__file__))


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


bill = {}
try:
    for r in json.loads(sh("modal billing report --for today --json --show-resources 2>/dev/null")):
        if str(r.get("description", "")).startswith("assay-lab"):
            bill[r["description"]] = bill.get(r["description"], 0) + float(r["cost"])
except Exception as e:  # noqa: BLE001
    print("billing report failed", e)
tmp = tempfile.mkdtemp()
sh(f"modal volume get assay-lab-dec04 spend {tmp}/ --force 2>/dev/null")
recs = [json.load(open(f)) for f in glob.glob(f"{tmp}/spend/*.json")]
gpu_recs = [r for r in recs if r.get("gpu")]
done_s = sum(r["wall_s"] + 90 for r in gpu_recs)
done_usd = done_s / 3600 * RATE
running = []
try:
    for a in json.loads(sh("modal app list --json 2>/dev/null")):
        d = a.get("description", ""); st = a.get("state", ""); tasks = int(a.get("tasks", 0) or 0)
        if d.startswith("assay-lab") and tasks > 0 and "stopped" not in st:
            created = a.get("created_at", "")
            running.append((d, created))
except Exception as e:  # noqa: BLE001
    print("app list failed", e)
now = time.time()
run_s = 0
for d, created in running:
    try:
        t = datetime.datetime.fromisoformat(created).timestamp()
    except Exception:  # noqa: BLE001
        t = now - 600
    run_s += max(0, now - t)
run_usd = run_s / 3600 * RATE
billed = sum(bill.values())
est = max(billed, done_usd + run_usd)
row = (f"| {datetime.datetime.now().strftime('%m-%d %H:%M')} | {len(gpu_recs)} finished GPU containers, {done_s/3600:.2f} h | {len(running)} running, "
       f"{run_s/3600:.2f} h | ${done_usd + run_usd:.2f} | ${billed:.2f} | **${est:.2f}** | {' '.join(sys.argv[1:])} |")
print(row)
print(json.dumps({k: round(v, 3) for k, v in sorted(bill.items())}))
with open(f"{HERE}/SPEND_LOG.md", "a") as f:
    f.write(row + "\n")
