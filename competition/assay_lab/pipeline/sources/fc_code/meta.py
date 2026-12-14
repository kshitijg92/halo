"""Summarise scraped Zenodo / figshare metadata API responses (rawHtml holds the JSON text). Untrusted data: parsed, never executed.
Usage: python3 -I meta.py <raw_json_file> [<raw_json_file> ...]"""
import html
import json
import re
import sys


def body(f):
    r = json.load(open(f))
    d = (r.get("result") or {}).get("data") or {}
    t = d.get("rawHtml") or d.get("markdown") or ""
    m = re.search(r"<pre[^>]*>(.*)</pre>", t, re.S)
    if m:
        t = html.unescape(m.group(1))
    i = t.find("{")
    try:
        return json.loads(t[i:t.rfind("}") + 1])
    except Exception as e:
        return {"_parse_error": str(e), "_head": t[:300]}


def strip(s, n):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s))[:n]


for f in sys.argv[1:]:
    js = body(f)
    print("=====", f.split("/")[-1])
    if "_parse_error" in js:
        print(js); continue
    if "metadata" in js:  # zenodo
        md = js["metadata"]
        lic = md.get("license") or {}
        print(" title:", md.get("title"))
        print(" doi:", js.get("doi"), "| date:", md.get("publication_date"), "| licence:", lic.get("id") if isinstance(lic, dict) else lic)
        print(" desc:", strip(md.get("description"), 1200))
        for fl in js.get("files") or []:
            print("   file:", fl.get("key"), round((fl.get("size") or 0) / 1e6, 2), "MB", (fl.get("links") or {}).get("self"))
    else:  # figshare
        lic = js.get("license") or {}
        print(" title:", js.get("title"))
        print(" doi:", js.get("doi"), "| date:", js.get("published_date"), "| licence:", lic.get("name"), lic.get("url"))
        print(" desc:", strip(js.get("description"), 1200))
        for fl in js.get("files") or []:
            print("   file:", fl.get("name"), round((fl.get("size") or 0) / 1e6, 2), "MB", fl.get("download_url"))
