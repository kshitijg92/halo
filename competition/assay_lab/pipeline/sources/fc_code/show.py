"""Compact viewer for fc_raw results (untrusted content; printed truncated, never executed).
Usage: python3 -I show.py <run_dir> [op_id_prefix] [--md N]"""
import glob
import json
import os
import sys

run = sys.argv[1]
pref = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
mdn = int(sys.argv[sys.argv.index("--md") + 1]) if "--md" in sys.argv else 1500


def short(x, n=200):
    s = str(x).replace("\n", " ")
    return s[:n]


for f in sorted(glob.glob(os.path.join(run, pref + "*.json"))):
    if os.path.basename(f).startswith("_"):
        continue
    r = json.load(open(f))
    op, res = r["op"], r.get("result")
    print("=" * 8, op["id"], op["kind"], r["status"], short(op.get("query") or op.get("url") or "", 150))
    if not isinstance(res, dict):
        print(short(res, 500)); continue
    if op["kind"] == "search":
        for k, v in (res.get("data") or {}).items():
            for it in v if isinstance(v, list) else []:
                print("  -", short(it.get("url"), 140), "|", short(it.get("title"), 90))
                print("      ", short(it.get("description"), 260))
    elif op["kind"] == "scrape":
        d = res.get("data") or {}
        md = d.get("markdown") or ""
        print("  title:", short((d.get("metadata") or {}).get("title"), 150), "| chars", len(md))
        print(md[:mdn])
        if not res.get("success"):
            print(short(res, 600))
    elif op["kind"] == "raw":
        d = res.get("data") or {}
        al = d.get("alexandria") if isinstance(d, dict) else None
        if not al:
            print(short(res, 1500)); continue
        for a in al:
            if "error" in a:
                print("  ERR", short(a["error"], 600)); continue
            print("  cost", a.get("creditsCost"), "records", a.get("records"))
            print(short(json.dumps(a.get("data")), mdn))
