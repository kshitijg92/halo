"""Check and optionally warm the public Methods r3 paper cache.

Place outside the evaluator. Use Python 3.11+ with -I -B. Pass --evaluator
the directory containing run_eval.py and the methods_eval package. The three
pinned release files must already be in --data. No Hub or model access.
Default is offline. Use --fetch once on CPU before reserving inference.
Pass the same --xml-dir as --nc-xml-dir to the evaluator on all reruns.
Keep this cache private. Do not redistribute the downloaded papers.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

PINS={
    "claims.jsonl":"0590f6903ae5371d8ee91f93bc017bfb25a7804ff2ff7626d231ee9511d776f8",
    "nc_claims.jsonl":"ef6ab21a04ffc216bee7d2f6095b2b2446519010fdbbe7389c31708a82518159",
    "prompts_open.jsonl":"067e7f3a1b16363a9d84a020cf626474657d176564f305ae410248ad4dfca4e8"
}
CODE={
    "data.py":"21da6bde0012827b3efece2aae4907c6af096d79c38cc67ffb8b81d8bc69937c",
    "shim.py":"fce7684875a38c1b94bc1bd33827e3efab98c2f8c2cdda30688d4d1cf24b9253",
    "nc.py":"357683a3c392a9b5e1072bc9f23275aa4d50dfa0921f95a60c1f744def24682e",
    "vendor/score_run1.py":"694a183291e0a81736e4ccf183c216f6cdbaef894b4957580ed5b6433d874e13"
}
ENDPOINT="https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"


class Failure(Exception):
    pass


def check(condition):
    if not condition:
        raise Failure()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(nc,missing,cache,once,report):
    # Collect only aggregate transport counts and time to response headers.
    allowed={ENDPOINT.format(pmcid=p) for p in missing}
    original=urllib.request.urlopen
    seen=set()
    first,status=Counter(),Counter()
    elapsed=[]
    def counted(req,*a,**kw):
        check(req.get_method()=="GET" and req.full_url in allowed and req.data is None)
        check(not req.has_header("Authorization") and not req.has_header("Cookie"))
        t=time.monotonic()
        new=req.full_url not in seen
        seen.add(req.full_url)
        tag="network_error"
        try:
            resp=original(req,*a,**kw)
            tag="http_"+str(resp.status)
            return resp
        except urllib.error.HTTPError as exc:
            tag="http_"+str(exc.code)
            raise
        finally:
            elapsed.append(time.monotonic()-t)
            status[tag]+=1
            if new:
                first[tag]+=1

    urllib.request.urlopen=counted
    try:
        if once:
            state={"last":0.0}
            result={p:nc._fetch_one(p,cache,state,1.05,120,()) for p in sorted(missing)}
        elif any(cache.iterdir()):
            # The released fetcher requires an empty destination. Fetch only
            # missing papers in private scratch and preserve every old file.
            with tempfile.TemporaryDirectory(dir=cache,prefix=".fill-") as temp:
                batch=Path(temp)
                result=nc.fetch_xml(missing,batch)
                for paper in missing:
                    if result[paper]["status"]!="ok":
                        continue
                    fresh=batch/(paper+".xml")
                    check(fresh.is_file() and not fresh.is_symlink())
                    with fresh.open("rb") as src, (cache/fresh.name).open("xb") as dst:
                        shutil.copyfileobj(src,dst)
        else:
            result=nc.fetch_xml(missing,cache)
        report["papers_fetched"]=sum(x["status"]=="ok" for x in result.values())
    finally:
        urllib.request.urlopen=original
        report.update(http_calls=len(elapsed),retry_calls=len(elapsed)-len(seen),
                      response_status=dict(status),first_response_status=dict(first))
        if elapsed:
            report["median_seconds_to_headers"]=round(statistics.median(elapsed),3)


def run(a,out):
    out["stage"]="integrity"
    check(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize)
    os.umask(0o077)
    root=a.evaluator.resolve(strict=True)
    source=a.data.resolve(strict=True)
    cache=a.xml_dir.absolute()
    check(not cache.is_symlink())
    check(cache.resolve() not in {source,root,root/"methods_eval"})
    os.environ.clear()
    os.environ.update(HOME=str(cache),PATH=os.defpath,TMPDIR=str(cache),LC_ALL="C.UTF-8")
    check(all(digest(root/"methods_eval"/name)==expected for name,expected in CODE.items()))
    check(all(digest(source/name)==expected for name,expected in PINS.items()))
    sys.path.insert(0,str(root))
    from methods_eval import shim,nc,data
    check(Path(nc.__file__).resolve()==(root/"methods_eval/nc.py").resolve())
    check(nc.EPMC==ENDPOINT and data.pinned()==PINS)
    loaded=shim.load()
    check(len(shim.verify_vendor())==14)
    out.update(data_pins_ok=3,vendor_pins_ok=14,code_pins_ok=4)

    out["stage"]="release"
    bundle=data.load(data.resolve(str(source),cache/"unused"))
    rows=bundle["nc"]
    check(len(bundle["open"])==140 and len(rows)==23 and len(bundle["claims"])==163)
    papers={r["pmcid"] for r in rows}
    check(len(papers)==18 and len({r["pmcid"] for r in bundle["claims"]})==95)
    check(all(re.fullmatch(r"PMC[0-9]+",p) for p in papers))
    del bundle
    out.update(shipped_prompt_hashes_ok=140,expected_papers=18,expected_reconstructed=23)

    out["stage"]="cache"
    network=a.fetch or a.fetch_once
    if network:
        cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    check(not cache.exists() or cache.is_dir())
    targets={p:cache/(p+".xml") for p in papers}
    check(all(not f.is_symlink() and (not f.exists() or f.is_file()) for f in targets.values()))
    missing={p for p,f in targets.items() if not f.is_file()}
    out["papers_at_start"]=18-len(missing)
    if network and missing:
        out["stage"]="public_fetch"
        fetch(nc,missing,cache,a.fetch_once,out)
    out["stage"]="verification"
    check(all(not f.is_symlink() for f in targets.values()))
    ok,checks=nc.rebuild(rows,cache,loaded)
    check(len(checks)==23 and len(ok)==sum(r["status"]=="ok" for r in checks))
    same=len({v["pmcid"] for v in checks if v.get("xml_same_as_test") is True})
    changed=len({v["pmcid"] for v in checks if v.get("xml_same_as_test") is False})
    out.update(papers_on_disk=sum(f.is_file() for f in targets.values()),
               xml_unchanged=same,xml_changed=changed,
               nc_prompt_hashes_ok=len(ok),all_prompt_hashes_ok=len(ok)+140)
    check(out["papers_on_disk"]==18 and len(ok)==23)
    out["stage"]="complete"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluator",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--xml-dir",type=Path,required=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--fetch",action="store_true",help="use the shipped retry policy for missing papers")
    modes.add_argument("--fetch-once",action="store_true",help="diagnostic only, one attempt per missing paper")
    a=p.parse_args()
    start=time.monotonic()
    out=dict(mode="fetch" if a.fetch else "once" if a.fetch_once else "offline",
             python=platform.python_version(),http_calls=0,status="incomplete")
    with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
        try:
            run(a,out)
            out["status"]="complete"
        except Exception as exc:
            out["error_class_only"]=type(exc).__name__
    out["elapsed_seconds"]=round(time.monotonic()-start,3)
    out["script_sha256"]=digest(Path(__file__))
    print(json.dumps(out,sort_keys=True,indent=2))
    return 0 if out["status"]=="complete" else 6


if __name__=="__main__":
    raise SystemExit(main())
