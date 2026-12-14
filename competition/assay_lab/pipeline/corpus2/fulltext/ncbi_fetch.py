"""Coordinator helper: fill corpus2/fulltext/xml/ with PMC full-text XML via NCBI E-utilities efetch (db=pmc), the
sanctioned PMC API, because Europe PMC's fullTextXML endpoint is degraded tonight. Same sample, same order, same file
contract as corpus2/code/fetch.py (<PMCID>.xml written via temp + os.replace; a paper already on disk or with .err is skipped).
Only articles that carry a <body> (full text) are written. Test papers refused. Generic UA, no email, <= 1 request/s.
Every request is logged to corpus2/fulltext/ncbi_ledger.jsonl.
Usage: python3 -I -B ncbi_fetch.py [BATCH=50] [MAX=4000]"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, os, re, time, urllib.request, urllib.error  # noqa: E401,E402
import xml.etree.ElementTree as ET  # noqa: E402
from pathlib import Path  # noqa: E402

C2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2")
sys.path.insert(0, str(C2 / "code"))
import common2 as C  # noqa: E402

OUT = C2 / "fulltext/xml"
LEDGER = C2 / "fulltext/ncbi_ledger.jsonl"
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
NS = {"xlink": "http://www.w3.org/1999/xlink", "mml": "http://www.w3.org/1998/Math/MathML",
      "xsi": "http://www.w3.org/2001/XMLSchema-instance", "ali": "http://www.niso.org/schemas/ali/1.0/"}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def get(ids):
    data = f"db=pmc&retmode=xml&tool=batch-client&id={','.join(ids)}".encode()
    req = urllib.request.Request(URL, data=data, headers={"User-Agent": "batch-client/1.0"})
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
                st = r.status
        except urllib.error.HTTPError as e:
            st, body = e.code, b""
        except Exception as e:  # network
            st, body = None, str(e).encode()[:200]
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"at": now(), "n_ids": len(ids), "first": ids[0], "attempt": attempt + 1, "status": st,
                                "bytes": len(body), "secs": round(time.time() - t0, 1)}) + "\n")
        if st == 200:
            return body
        time.sleep(5 * (attempt + 1))
    return None


def split_articles(body):
    txt = body.decode("utf-8", "replace")
    out = []
    for m in re.finditer(r"<article[\s>]", txt):
        s = m.start()
        e = txt.find("</article>", s)
        if e < 0:
            continue
        out.append(txt[s:e + len("</article>")])
    return out


def fix_ns(a):
    head_end = a.find(">")
    head = a[:head_end]
    add = "".join(f' xmlns:{p}="{u}"' for p, u in NS.items() if f"{p}:" in a and f"xmlns:{p}=" not in head)
    return a[:head_end] + add + a[head_end:]


def pmcid_of(root):
    for el in root.iter("article-id"):
        t = el.get("pub-id-type")
        v = (el.text or "").strip()
        if t in ("pmc", "pmcid", "pmcaid") and v:
            v = v if v.startswith("PMC") else "PMC" + v
            if v[3:].isdigit():
                return v
    return None


def main():
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    mx = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    rows = sorted(C.read(C2 / "search/sample.jsonl"), key=lambda x: x["sample_order"])[:mx]
    todo = [r["pmcid"] for r in rows if not (OUT / f"{r['pmcid']}.xml").exists() and not (OUT / f"{r['pmcid']}.err").exists()
            and not C.is_test(r["pmcid"])]
    print(json.dumps({"start": now(), "sample": len(rows), "todo": len(todo)}), flush=True)
    stats = {"written": 0, "no_body": 0, "parse_fail": 0, "not_requested": 0, "already": 0, "batch_fail": 0}
    for i in range(0, len(todo), batch):
        ids = [p for p in todo[i:i + batch] if not (OUT / f"{p}.xml").exists()]
        if not ids:
            continue
        body = get([p[3:] for p in ids])
        time.sleep(1.0)
        if body is None:
            stats["batch_fail"] += 1
            continue
        want = set(ids)
        for a in split_articles(body):
            try:
                root = ET.fromstring(a)
            except ET.ParseError:
                try:
                    a = fix_ns(a)
                    root = ET.fromstring(a)
                except ET.ParseError:
                    stats["parse_fail"] += 1
                    continue
            pid = pmcid_of(root)
            if pid not in want:
                stats["not_requested"] += 1
                continue
            if root.find(".//body") is None:
                stats["no_body"] += 1
                continue
            fp = OUT / f"{pid}.xml"
            if fp.exists():
                stats["already"] += 1
                continue
            b = ('<?xml version="1.0" encoding="UTF-8"?>' + a).encode("utf-8")
            tmp = OUT / f".{pid}.xml.ncbi.tmp"
            tmp.write_bytes(b)
            os.replace(tmp, fp)
            stats["written"] += 1
        print(json.dumps({"at": now(), "done": min(i + batch, len(todo)), **stats}), flush=True)
    print(json.dumps({"finished": now(), **stats}), flush=True)


if __name__ == "__main__":
    main()
