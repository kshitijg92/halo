"""corpus2 step 3: fetch Europe PMC fullTextXML for the sampled papers (untrusted data; written under fulltext/xml/ only).
- Resumable: a paper with fulltext/xml/<PMCID>.xml or .err is skipped. Clean stop: touch fulltext/STOP.
- Reuse: a sampled, non-test paper already on disk under casestudy/raw/europepmc/fulltext/ is copied (no request).
- Each download is validated (parses as XML, has <article> root or an <article> element) and written to a temp file, then
  os.replace'd into place. Final failures (404 etc., 'invalid_xml') leave a <PMCID>.err marker; transient ones (429/5xx/network, after 3 attempts)
  leave no marker, so a re-run retries them. Papers are fetched in the sample's round-robin order (balanced prefix).
- Politeness: epmc_client (<= 4 req/s, generic UA, retry/backoff on 429/5xx); every attempt logged to fulltext/ledger.jsonl.
Run (under systemd-run): python3 -I -B code/fetch.py [WORKERS] [MAX]   -> fulltext/fetch_results.jsonl"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402
import epmc_client as E  # noqa: E402

OUT = C.FULLTEXT
STOPFILE = C.C2 / "fulltext/STOP"  # touch it to stop cleanly; delete it before a re-run


def valid(b):
    try:
        root = ET.fromstring(b)
    except ET.ParseError:
        return False
    return root.tag == "article" or root.find(".//article") is not None


def fetch_one(args):
    client, pmcid = args
    assert pmcid.startswith("PMC") and pmcid[3:].isdigit()
    fp, bad = OUT / f"{pmcid}.xml", OUT / f"{pmcid}.err"
    if STOPFILE.exists():
        return {"pmcid": pmcid, "result": "skipped_stopfile"}  # clean stop: in-flight requests finish and are logged
    if fp.exists():
        return {"pmcid": pmcid, "result": "cached"}
    if bad.exists():
        return {"pmcid": pmcid, "result": "cached_err:" + bad.read_text().strip()}
    if C.is_test(pmcid):
        return {"pmcid": pmcid, "result": "refused_test_paper"}
    src = C.CS_FULLTEXT / f"{pmcid}.xml"
    if src.exists():
        b = src.read_bytes()
        if valid(b):
            tmp = OUT / f".{pmcid}.xml.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, fp)
            return {"pmcid": pmcid, "result": "reused_casestudy", "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    st, body = client.get(f"{E.BASE}{pmcid}/fullTextXML")
    if st == 200 and valid(body):
        tmp = OUT / f".{pmcid}.xml.tmp"
        tmp.write_bytes(body)
        os.replace(tmp, fp)
        return {"pmcid": pmcid, "result": "ok", "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    why = "invalid_xml" if st == 200 else str(st if st is not None else "fail")
    if st in E.RETRY_STATUS or st is None:
        return {"pmcid": pmcid, "result": "transient:" + why}  # no marker: a re-run retries it
    bad.write_text(why)
    return {"pmcid": pmcid, "result": "err:" + why}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    mx = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sorted(C.read(C.C2 / "search/sample.jsonl"), key=lambda x: x["sample_order"])  # round-robin order
    sample = [x["pmcid"] for x in rows][:mx]
    assert len(sample) <= 4000
    client = E.Client(C.C2 / "fulltext/ledger.jsonl", "fetch_w%d" % workers, max_attempts=3, timeout=120)
    res = []
    with ThreadPoolExecutor(max_workers=workers) as ex, open(C.C2 / "fulltext/fetch_results.jsonl", "a", encoding="utf-8") as f:
        for r in ex.map(fetch_one, [(client, p) for p in sample]):  # appended as results arrive (in sample order)
            res.append(r)
            f.write(json.dumps({**r, "run_start": client.run_start}) + "\n")
            f.flush()
    print(json.dumps({"run_start": client.run_start, "finished": E.date_now(), "papers": len(sample),
                      "results": dict(Counter(r["result"].split(":")[0] for r in res)), "http_requests": client.n}))


if __name__ == "__main__":
    main()
