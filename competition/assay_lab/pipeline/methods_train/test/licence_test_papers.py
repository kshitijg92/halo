"""Licence of each Methods-test paper (TEST_PROTOCOL.md §3/§6), from the paper's JATS <license> / ali:license_ref elements via
casestudy textutil.classify_licence, cross-checked against casestudy/work/papers.jsonl's own 'licence'. Writes keys/test_paper_licence.json."""
import sys
sys.dont_write_bytecode = True
import json, glob, re, collections  # noqa: E401,E402
A = "/workspace/participant/halo-assay-investigator/assay_lab/"
sys.path.insert(0, A + "casestudy/code")
import textutil  # noqa: E402
papers = sorted({json.loads(l)["paper"] for l in open(A + "gateA_methods/inputs_methods.jsonl")})
meta = {}
for l in open(A + "casestudy/work/papers.jsonl"):
    r = json.loads(l)
    pid = r.get("pmcid") or r.get("paper") or r.get("id")
    if pid: meta[pid] = r.get("licence")
lic, dis = {}, []
for p in papers:
    x = open(glob.glob(A + "casestudy/raw/europepmc/fulltext/" + p + "*")[0], encoding="utf-8", errors="replace").read()
    m = re.findall(r"<license\b.*?</license>", x, re.S) + re.findall(r"<ali:license_ref[^>]*>.*?</ali:license_ref>", x, re.S)
    lic[p] = textutil.classify_licence(" ".join(m)) if m else "no-licence-element"
    if p in meta and meta[p] != lic[p]:
        dis.append((p, lic[p], meta[p]))
json.dump(lic, open(A + "methods_train/test/keys/test_paper_licence.json", "w"), indent=0)
print("papers", len(papers), dict(collections.Counter(lic.values())), "| in papers.jsonl:", sum(p in meta for p in papers), "| disagreements:", dis)
