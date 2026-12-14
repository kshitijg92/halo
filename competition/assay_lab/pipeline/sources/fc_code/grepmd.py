"""Print lines of a scraped page's markdown that contain any keyword. Usage: python3 -I grepmd.py <raw_json> <width> <maxn> kw1 kw2 ..."""
import json, sys
f, width, maxn, kws = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [k.lower() for k in sys.argv[4:]]
d = (json.load(open(f)).get("result") or {}).get("data") or {}
m = d.get("markdown") or d.get("rawHtml") or ""
print("=====", f.split("/")[-1], len(m))
n = 0
for line in m.splitlines():
    if any(k in line.lower() for k in kws) and len(line.strip()) > 3:
        print("  ", line.strip()[:width]); n += 1
        if n >= maxn: break
