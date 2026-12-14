"""corpus2 step 1: Europe PMC REST search for open-access research articles whose Methods name a growth/viability assay and whose
text reports IC50/GI50/EC50/LC50 or viability on cancer cell lines (any line). One query per (assay family, publication year),
2008-2025; resultType=core (gives licence, pubTypeList, journal), relevance order, PAGES pages of 100 via cursorMark.
Raw responses are untrusted data, cached one file per (family, year, page) under search/raw/ (resumable). Every HTTP attempt is
logged to search/ledger.jsonl (epmc_client). <= 4 req/s, generic UA, no personal details.
Run: python3 -I -B code/search.py [PAGES] [WORKERS]   -> search/queries.jsonl"""
import hashlib
import json
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/casestudy/code")
import csguard  # noqa: E402  (refuses final/sealed/secret paths)

csguard.install()
import epmc_client as E  # noqa: E402

C2 = HERE.parent
RAW = C2 / "search/raw"
YEARS = list(range(2008, 2026))
# Assay families: Methods-section terms (section-scoped METHODS: field). Order is fixed (used as a tie-break later).
FAMILIES = {
    "mtt": '"MTT" OR "thiazolyl blue" OR "dimethylthiazol-2-yl)-2,5-diphenyltetrazolium"',
    "mts": '"MTS assay" OR "MTS reagent" OR "MTS solution" OR "AQueous One"',
    "cck8": '"CCK-8" OR "CCK8" OR "Cell Counting Kit-8" OR "Cell Counting Kit 8"',
    "wst_xtt": '"WST-1" OR "WST-8" OR "WST" OR "XTT"',
    "srb": '"sulforhodamine B" OR "sulforhodamine" OR "SRB assay" OR "SRB"',
    "celltiter_glo": '"CellTiter-Glo" OR "CellTiter Glo" OR "ATPlite" OR "ATP-based luminescent" OR "CellTiter-Lumi"',
    "resazurin": '"resazurin" OR "alamarBlue" OR "alamar blue" OR "PrestoBlue" OR "CellTiter-Blue"',
    "crystal_violet": '"crystal violet"',
    "cell_count": '"trypan blue" OR "hemocytometer" OR "haemocytometer" OR "Coulter counter" OR "automated cell counter" OR '
                  '"cells were counted"',
}
COMMON = ('(IC50 OR "IC 50" OR GI50 OR EC50 OR LC50 OR "half maximal inhibitory" OR "half-maximal inhibitory" OR '
          '"cell viability" OR "% viability" OR "percent viability")'
          ' AND ("cell line" OR "cell lines")'
          ' AND (cancer OR tumor OR tumour OR carcinoma OR leukemia OR leukaemia OR lymphoma OR myeloma OR melanoma OR glioma OR '
          'glioblastoma OR sarcoma OR neuroblastoma)'
          ' AND OPEN_ACCESS:y AND HAS_FT:y AND IN_EPMC:y AND PUB_TYPE:"research-article" AND NOT SRC:PPR')


def query(fam, year):
    return f"METHODS:({FAMILIES[fam]}) AND {COMMON} AND PUB_YEAR:{year}"


def run_job(args):
    client, fam, year, pages = args
    q = query(fam, year)
    cursor, metas = "*", []
    for page in range(1, pages + 1):
        fp = RAW / f"q_{fam}_{year}_p{page}.json"
        if fp.exists():
            d = json.loads(fp.read_text())
            if d["meta"]["status"] == 200:
                metas.append(d["meta"])
                cursor = d["meta"].get("next_cursor")
                if not cursor or d["meta"]["n_results"] < 100:
                    break
                continue
        url = E.BASE + "search?" + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": 100, "resultType": "core",
                                                            "synonym": "false", "cursorMark": cursor})
        st, body = client.get(url)
        try:
            js = json.loads(body)
        except Exception:  # noqa: BLE001
            js = {"non_json": body[:2000].decode("utf-8", "replace")}
        res = (((js.get("resultList") or {}).get("result")) or []) if isinstance(js, dict) else []
        meta = {"family": fam, "year": year, "page": page, "query": q, "status": st,
                "hitCount": js.get("hitCount") if isinstance(js, dict) else None, "n_results": len(res),
                "next_cursor": js.get("nextCursorMark") if isinstance(js, dict) else None, "file": fp.name,
                "sha256": hashlib.sha256(body).hexdigest()}
        if st == 200:
            fp.write_text(json.dumps({"meta": meta, "response": js}))
        metas.append(meta)
        if st != 200 or len(res) < 100 or not meta["next_cursor"]:
            break
        cursor = meta["next_cursor"]
    return metas


def main():
    pages = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    client = E.Client(C2 / "search/ledger.jsonl", f"search_p{pages}")
    jobs = [(client, f, y, pages) for f in FAMILIES for y in YEARS]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = [m for ms in ex.map(run_job, jobs) for m in ms]
    (C2 / "search/queries.jsonl").write_text("".join(json.dumps(m) + "\n" for m in out))
    print(json.dumps({"run_start": client.run_start, "queries": len(jobs), "pages": len(out),
                      "non200": sum(m["status"] != 200 for m in out), "http_requests_this_run": client.n,
                      "sum_hitCount_page1": sum((m["hitCount"] or 0) for m in out if m["page"] == 1),
                      "results": sum(m["n_results"] for m in out), "finished": E.date_now()}))


if __name__ == "__main__":
    main()
