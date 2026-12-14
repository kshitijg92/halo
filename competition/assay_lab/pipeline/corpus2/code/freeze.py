"""corpus2: freeze the fetched set. Writes fulltext/MANIFEST.tsv (header line with the `date` time, then PMCID, sha256, bytes for
every fulltext/xml/PMC*.xml that parses). Units, the fetch report, request building and HASHES read ONLY this manifest, so they
agree with each other while the fetch may still be running (interim checkpoints). Also writes fulltext/fetch_counts.json:
fetch outcomes derived from fulltext/ledger.jsonl (every HTTP attempt) plus the files on disk, not from fetch_results.jsonl
(which misses papers that were in flight when a run was killed).
fetch_source (4th MANIFEST column), decided per file from evidence, never from file shape or mtime:
  europepmc_fetch        this lane's Europe PMC client logged an HTTP 200 for the PMCID whose body length equals the file size,
                         or fetch_results.jsonl recorded a matching sha256 ("ok");
  casestudy_cache_reuse  the file's sha256 equals the copy under casestudy/raw/europepmc/fulltext/;
  external               anything else. These were written into fulltext/xml/ by a process outside this lane (fulltext/
                         NCBI_FETCH_NOTE.md attributes them to the coordinator, NCBI E-utilities efetch db=pmc; unverifiable here).
                         This lane made no NCBI request and never ran fulltext/ncbi_fetch.py.
Run: python3 -I -B code/freeze.py [LABEL]"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402

MANIFEST = C.C2 / "fulltext/MANIFEST.tsv"


def read_manifest():
    rows = []
    for x in MANIFEST.read_text().splitlines():
        if x.startswith("#") or not x.strip():
            continue
        pid, sha, nb = x.split("\t")[:3]
        rows.append((pid, sha, int(nb)))
    return rows


def read_sources():
    """-> {PMCID: fetch_source} from the MANIFEST's 4th column."""
    out = {}
    for x in MANIFEST.read_text().splitlines():
        if x.startswith("#") or not x.strip():
            continue
        f = x.split("\t")
        out[f[0]] = f[3]
    return out


def fetch_source(pid, sha, nb, ok_bytes, ok_sha):
    if nb in ok_bytes.get(pid, ()) or ok_sha.get(pid) == sha:
        return "europepmc_fetch"
    cs = C.CS_FULLTEXT / f"{pid}.xml"
    if cs.exists() and C.sha_file(cs) == sha:
        return "casestudy_cache_reuse"
    return "external"


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "checkpoint"
    now = C.date_now()
    sample = {x["pmcid"]: x for x in C.read(C.C2 / "search/sample.jsonl")}
    led = C.read(C.C2 / "fulltext/ledger.jsonl") if (C.C2 / "fulltext/ledger.jsonl").exists() else []
    ok_bytes, ok_sha = {}, {}
    for r in led:
        if r["status"] == 200:
            ok_bytes.setdefault(r["url"].rstrip("/").split("/")[-2], set()).add(r["bytes"])
    for r in C.read(C.C2 / "fulltext/fetch_results.jsonl"):
        if r.get("result") == "ok" and r.get("sha256"):
            ok_sha[r["pmcid"]] = r["sha256"]
    rows, bad = [], 0
    for p in sorted(C.FULLTEXT.glob("PMC*.xml")):
        b = p.read_bytes()
        try:
            ET.fromstring(b)
        except ET.ParseError:
            bad += 1
            continue
        assert p.stem in sample and not C.is_test(p.stem)
        sh = hashlib.sha256(b).hexdigest()
        rows.append((p.stem, sh, len(b), fetch_source(p.stem, sh, len(b), ok_bytes, ok_sha)))
    MANIFEST.write_text(f"# corpus2 fulltext manifest ({label}); frozen {now} (`date`); {len(rows)} XML files; "
                        "columns: PMCID, sha256, bytes, fetch_source (see code/freeze.py)\n"
                        + "".join(f"{a}\t{b}\t{c}\t{d}\n" for a, b, c, d in rows))
    src = {a: d for a, _, _, d in rows}
    last, n_att = {}, Counter()
    for r in led:
        pid = r["url"].rstrip("/").split("/")[-2]
        last[pid] = r["status"]
        n_att[str(r["status"])] += 1
    on = {a for a, _, _, _ in rows}
    errs = {p.stem: p.read_text().strip() for p in C.FULLTEXT.glob("PMC*.err")}
    reused = sorted(p for p in on if src[p] == "casestudy_cache_reuse")
    attempted = set(last) | set(reused)
    ext = sorted(p for p in on if src[p] == "external")
    nl = C.C2 / "fulltext/ncbi_ledger.jsonl"
    nled = C.read(nl) if nl.exists() else []
    foreign = {f: (C.sha_file(C.C2 / "fulltext" / f) if (C.C2 / "fulltext" / f).exists() else None)
               for f in ("NCBI_FETCH_NOTE.md", "ncbi_fetch.py", "ncbi_ledger.jsonl")}
    fails_transient = sorted(p for p in attempted if p not in on and p not in errs)
    st = {"frozen_at": now, "label": label, "sampled": len(sample), "xml_in_manifest": len(rows), "xml_unparseable_skipped": bad,
          "fetch_source_counts": dict(Counter(src.values())),
          "fetched_from_epmc": sum(1 for p in on if src[p] == "europepmc_fetch"), "reused_from_casestudy": len(reused),
          "external_files": len(ext), "external_attempted_by_lane_client": sum(1 for p in ext if p in last),
          "external_note": "written into fulltext/xml/ by a process outside this lane; fulltext/NCBI_FETCH_NOTE.md attributes them to "
                           "the coordinator (NCBI E-utilities efetch db=pmc); this lane made 0 NCBI requests and cannot verify the "
                           "attribution",
          "external_ncbi_ledger": {"rows": len(nled), "by_status": dict(Counter(str(r.get("status")) for r in nled)),
                                   "ids_requested_sum": sum(r.get("n_ids", 0) for r in nled if r.get("attempt") == 1),
                                   "first_at": nled[0].get("at") if nled else None, "last_at": nled[-1].get("at") if nled else None},
          "foreign_files_sha256": foreign,
          "final_err_markers": dict(Counter(errs.values())), "attempted": len(attempted),
          "attempted_not_on_disk_transient": len(fails_transient), "not_attempted_by_lane_client": len(set(sample) - attempted),
          "http_attempts_by_status": dict(n_att), "http_attempts_total": len(led),
          "frozen_by_family": dict(Counter(sample[p]["family"] for p in on)),
          "frozen_by_family_x_source": {f"{f}|{s_}": n for (f, s_), n in sorted(Counter((sample[p]["family"], src[p]) for p in on).items())},
          "frozen_by_pubyear_x_source": {f"{y}|{s_}": n for (y, s_), n in sorted(Counter((sample[p]["year"], src[p]) for p in on).items())},
          "frozen_by_pubyear": dict(sorted(Counter(sample[p]["year"] for p in on).items())),
          "frozen_family_x_year": {f"{f}|{y}": n for (f, y), n in sorted(Counter((sample[p]["family"], sample[p]["year"])
                                                                                for p in on).items())},
          "max_sample_order_on_disk": max((sample[p]["sample_order"] for p in on), default=None),
          "holes_below_max_order": sum(1 for p, x in sample.items() if x["sample_order"] <= max((sample[q]["sample_order"]
                                       for q in on), default=-1) and p not in on)}
    (C.C2 / "fulltext/fetch_counts.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps({k: v for k, v in st.items() if k != "frozen_family_x_year"}, indent=1))


if __name__ == "__main__":
    main()
