"""Per-container spend table from /vol/spend records (results/spend/*.json) + Modal billing report per app. Prints markdown."""
import glob, json, subprocess, datetime
RATE_GPU, RATE_ALL = 3.95, 3.95 + 4 * 0.0473 + 32 * 0.008
recs = sorted((json.load(open(f)) for f in glob.glob("results/spend/*.json")), key=lambda r: r["start"])
bill = {}
for r in json.loads(subprocess.run("modal billing report --for today --json --show-resources", shell=True, capture_output=True, text=True).stdout or "[]"):
    if str(r.get("description", "")).startswith("assay-lab"):
        b = bill.setdefault(r["description"], {})
        b[r["resource"]] = b.get(r["resource"], 0) + float(r["cost"])
print("| # | Container (job label) | GPU | Start (PST) | GPU-seconds (function wall) | Est. $ (H100 list + CPU/mem request, +90 s cold start) | Running total $ |")
print("|---|---|---|---|---:|---:|---:|")
tot = 0
for i, r in enumerate(recs, 1):
    if r.get("gpu"):
        usd = (r["wall_s"] + 90) / 3600 * RATE_ALL
    else:
        usd = r["wall_s"] / 3600 * (4 * 0.0473 + 8 * 0.008)
    tot += usd
    t = datetime.datetime.fromtimestamp(r["start"]).strftime("%H:%M")
    print(f"| {i} | {r['kind']}:{r['label']} | {r.get('gpu') or 'CPU'} | {t} | {r['wall_s']:.0f} | {usd:.2f} | {tot:.2f} |")
print(f"\nGPU-seconds total: {sum(r['wall_s'] for r in recs if r.get('gpu')):.0f} s ({sum(r['wall_s'] for r in recs if r.get('gpu'))/3600:.2f} H100-hours) across {sum(1 for r in recs if r.get('gpu'))} GPU containers.\n")
print("Modal billing report (today, metered, per app; resource breakdown):\n")
print("| App | H100 $ | CPU $ | Memory $ | Other $ | Total $ |")
print("|---|---:|---:|---:|---:|---:|")
gt = 0
for app, b in sorted(bill.items()):
    h = b.get("H100", 0); c = b.get("CPU", 0); m = b.get("Memory", 0); o = sum(v for k, v in b.items() if k not in ("H100", "CPU", "Memory"))
    gt += h + c + m + o
    print(f"| {app} | {h:.2f} | {c:.2f} | {m:.2f} | {o:.2f} | {h + c + m + o:.2f} |")
print(f"| **all assay-lab-*** | | | | | **{gt:.2f}** |")
