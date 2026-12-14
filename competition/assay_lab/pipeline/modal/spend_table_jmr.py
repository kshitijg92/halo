"""Per-container spend table for the JM-R batch (records gpu_jmr_* in assay_lab/jmr/results/spend) + Modal billing report for
assay-lab-jmr-* apps. Prints markdown. Same method as spend_table_jm.py."""
import glob, json, subprocess, datetime  # noqa: E401
RATE = 3.95 + 4 * 0.0473 + 32 * 0.008
J = "/workspace/participant/halo-assay-investigator/assay_lab/jmr"
recs = sorted((json.load(open(f)) for f in glob.glob(f"{J}/results/spend/gpu_jmr_*.json")), key=lambda r: r["start"])
bill = {}
for r in json.loads(subprocess.run("modal billing report --for today --json --show-resources", shell=True, capture_output=True, text=True).stdout or "[]"):
    if str(r.get("description", "")).startswith("assay-lab-jmr"):
        b = bill.setdefault(r["description"], {}); b[r["resource"]] = b.get(r["resource"], 0) + float(r["cost"])
print("| # | Container (job label) | Start (PST) | GPU-seconds (function wall) | Est. $ (incl. 90 s allowance) | Running total $ |")
print("|---|---|---|---:|---:|---:|")
tot = 0
for i, r in enumerate(recs, 1):
    usd = (r["wall_s"] + 90) / 3600 * RATE; tot += usd
    print(f"| {i} | {r['label']} | {datetime.datetime.fromtimestamp(r['start']).strftime('%H:%M')} | {r['wall_s']:.0f} | {usd:.2f} | {tot:.2f} |")
print(f"\nGPU-seconds total: {sum(r['wall_s'] for r in recs):.0f} s ({sum(r['wall_s'] for r in recs)/3600:.2f} H100-hours) across {len(recs)} GPU containers.\n")
print("| App | H100 $ | CPU $ | Memory $ | Other $ | Total $ |")
print("|---|---:|---:|---:|---:|---:|")
gt = 0
for app, b in sorted(bill.items()):
    h, c, m = b.get("H100", 0), b.get("CPU", 0), b.get("Memory", 0); o = sum(v for k, v in b.items() if k not in ("H100", "CPU", "Memory"))
    gt += h + c + m + o
    print(f"| {app} | {h:.2f} | {c:.2f} | {m:.2f} | {o:.2f} | {h + c + m + o:.2f} |")
print(f"| **all assay-lab-jmr-*** | | | | | **{gt:.2f}** |")
