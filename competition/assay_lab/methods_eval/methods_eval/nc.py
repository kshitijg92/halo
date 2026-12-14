"""NC claims: ship no paper text, rebuild the exact extract prompt at run time from the paper's JATS XML.

What ships per NC claim (data/nc_claims.jsonl, built by build_eval_data.py) - no paper text:
  claim_id, pmcid, prompt_sha256 (canonical JSON, core.prompt_sha), xml_sha256 (the XML the test used, for drift diagnosis),
  rebuild = {unit_id, unit_kind, screen_line (ALMANAC cell-line name), screen_nsc (ALMANAC drug NSC; the name comes from the
             vendored aliases.py), extracted: {field: null | {"value": v} | {"spans": [...]}}}
  * "value": numbers, booleans, and the extractor's fixed-schema values (claim_type, value_relation, readout, data_origin) when
    they are one of the schema's allowed strings (casestudy/code/make_extract_reqs.py).
  * "spans": every string taken from the paper (line and drug as written, value_raw, dose_raw, quote): a list whose items are
    [start, end] character offsets into the rebuilt unit's haystack (unit text + prev + next + methods hint, joined by '\\n'),
    or short literals with no letter or digit (e.g. ' ... ' where the extractor elided words). A field of several pieces must
    use pieces of >= 5 characters (MIN_PIECE), so offsets cannot spell out text letter by letter.
At run time: fetch XML -> vendored casestudy units.parse_xml -> find the unit by unit_id (a hash of its text) -> decode the
fields -> vendored build_inputs.build -> vendored build_prompts.render -> compare sha256. A claim whose prompt does not reproduce
byte-identically is EXCLUDED and reported (never scored, never silently)."""
import http.client
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

from . import core

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
SCHEMA_ENUMS = {  # make_extract_reqs.py SCHEMA (the gpt-oss-120b extractor's allowed values)
    "claim_type": {"ic50", "gi50", "tgi", "lc50", "effect_at_dose", "net_kill_at_dose", "resistant_up_to", "qualitative",
                   "not_a_claim"},
    "value_relation": {"=", "<", ">", "~"},
    "readout": {"MTT", "MTS", "XTT", "CCK-8/WST", "SRB", "CellTiter-Glo/ATP", "resazurin/alamarBlue", "crystal violet", "cell count",
                "colony formation", "other", "not stated"},
    "data_origin": {"this_study", "cited_work", "public_database"},
}
TEXT_FIELDS = ("line", "drug", "value_raw", "dose_raw", "quote")
SCALAR_FIELDS = ("value_uM", "dose_uM", "viability_pct", "exposure_h", "single_agent", "parental_line")
EXTRACTED_KEYS = TEXT_FIELDS + SCALAR_FIELDS + tuple(SCHEMA_ENUMS)   # exactly the keys build_inputs.claim_block reads


MIN_PIECE = 5   # a field made of several pieces must use pieces of >= 5 characters (no letter-by-letter reconstruction)


class NotEncodable(ValueError):
    pass


def _pieces_ok(segs, min_piece=MIN_PIECE):
    spans = [x for x in segs if isinstance(x, list)]
    return len(spans) <= 1 or all(b - a >= min_piece for a, b in spans)


def haystack(u):
    return "\n".join([u.get("text") or "", u.get("prev") or "", u.get("next") or "", u.get("methods_hint") or ""])


def decode(segs, hay, min_piece=MIN_PIECE):
    if not _pieces_ok(segs, min_piece):
        raise ValueError(f"multi-piece field with a piece shorter than {min_piece} characters")
    out = []
    for x in segs:
        if isinstance(x, list):
            a, b = x
            if not (0 <= a <= b <= len(hay)):
                raise ValueError(f"span {x} outside the unit haystack ({len(hay)} chars)")
            out.append(hay[a:b])
        elif isinstance(x, str) and not any(ch.isalnum() for ch in x):
            out.append(x)
        else:
            raise ValueError(f"bad segment {x!r}")
    return "".join(out)


def encode(s, hay, min_piece=MIN_PIECE):
    """Greedy longest-match cover of s by substrings of hay; uncovered characters must be non-alphanumeric literals."""
    segs, i = [], 0
    while i < len(s):
        lo, hi = 0, len(s) - i
        while lo < hi:                       # substring containment is monotone in length -> binary search
            mid = (lo + hi + 1) // 2
            if s[i:i + mid] in hay:
                lo = mid
            else:
                hi = mid - 1
        piece = s[i:i + lo]
        if lo and (lo >= 3 or any(ch.isalnum() for ch in piece)):
            k = hay.find(piece)
            segs.append([k, k + lo])
            i += lo
            continue
        ch = s[i]
        if ch.isalnum():
            raise NotEncodable(f"character {i} of a {len(s)}-char field is not in the unit text")
        if segs and isinstance(segs[-1], str):
            segs[-1] += ch
        else:
            segs.append(ch)
        i += 1
    if not _pieces_ok(segs, min_piece):
        raise NotEncodable(f"not a sequence of verbatim pieces of the unit (a piece is shorter than {min_piece} characters)")
    if decode(segs, hay, min_piece) != s:
        raise NotEncodable("round trip failed")
    return segs


def ship_record(c, u, drugs, min_piece=MIN_PIECE):
    """Build-time (owner's machine): the non-text rebuild record for one pipeline claim c on unit u. drugs = aliases.DRUGS.
    min_piece < MIN_PIECE is for build-time validation of open claims only (their records are never shipped)."""
    hay = haystack(u)
    e = c["extracted"]
    ex = {}
    for k in EXTRACTED_KEYS:
        v = e.get(k)
        if v is None:
            ex[k] = None
        elif k in SCALAR_FIELDS:
            if not isinstance(v, (int, float, bool)):
                raise NotEncodable(f"{k} is not a number/boolean: {type(v).__name__}")
            ex[k] = {"value": v}
        elif k in SCHEMA_ENUMS and v in SCHEMA_ENUMS[k]:
            ex[k] = {"value": v}
        else:
            ex[k] = {"spans": encode(str(v), hay, min_piece)} if isinstance(v, str) else None
            if not isinstance(v, str):
                raise NotEncodable(f"{k} has type {type(v).__name__}")
    if drugs[c["nsc"]][0] != c["drug"]:
        raise NotEncodable(f"screen drug {c['drug']!r} is not aliases.DRUGS[{c['nsc']}] canonical name")
    return {"unit_id": c["unit_id"], "unit_kind": c["unit_kind"], "screen_line": c["line"], "screen_nsc": c["nsc"],
            "extracted": ex}


def claim_from_record(pmcid, rec, u, drugs, min_piece=MIN_PIECE):
    """Run-time: the claim dict build_inputs.build reads, from a rebuild record and the rebuilt unit."""
    hay = haystack(u)
    ex = {}
    for k in EXTRACTED_KEYS:
        f = rec["extracted"].get(k)
        ex[k] = None if f is None else (f["value"] if "value" in f else decode(f["spans"], hay, min_piece))
    return {"paper": pmcid, "unit_id": rec["unit_id"], "unit_kind": rec["unit_kind"], "line": rec["screen_line"],
            "nsc": rec["screen_nsc"], "drug": drugs[rec["screen_nsc"]][0], "sentence": None, "extracted": ex}


@contextmanager
def patched_common(C, claims_by_eid, units_by_id, xml_dir):
    """build_inputs.build(eid) reads C.claim_for_episode()[eid], C.units()[unit_id] and C.paper(pmcid) (FULLTEXT/<pmcid>.xml).
    Point them at the rebuilt records for the duration (module attributes only; the vendored files are untouched)."""
    saved = (C.claim_for_episode, C.units, C.FULLTEXT)
    C.claim_for_episode = lambda: claims_by_eid
    C.units = lambda: units_by_id
    C.FULLTEXT = Path(xml_dir)
    C.paper.cache_clear()
    try:
        yield
    finally:
        C.claim_for_episode, C.units, C.FULLTEXT = saved
        C.paper.cache_clear()


def _fetch_one(p, dest, state, gap, timeout, backoff):
    """One paper, attempts paced >= gap s apart and spaced by `backoff` (seconds before attempt k+1). Retries network
    errors, 429 and 5xx; stops at other 4xx. Returns the record."""
    rec = {"status": "fetch_failed"}
    for att, extra in enumerate((0,) + tuple(backoff)):
        if extra:
            time.sleep(extra)
        w = state["last"] + gap - time.monotonic()
        if w > 0:
            time.sleep(w)
        state["last"] = time.monotonic()
        try:
            req = urllib.request.Request(EPMC.format(pmcid=p), headers={"User-Agent": core.UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
            (dest / f"{p}.xml").write_bytes(b)
            return {"status": "ok", "sha256": core.sha_bytes(b), "bytes": len(b), "attempts": att + 1}
        except urllib.error.HTTPError as e:
            rec = {"status": f"http_{e.code}", "attempts": att + 1}
            if e.code < 500 and e.code != 429:
                return rec
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            rec = {"status": "network_error", "error": type(e).__name__, "attempts": att + 1}
    return rec


def fetch_xml(pmcids, dest, gap=1.05, log=lambda *a: None, timeout=120, backoff=(5, 15, 45), second_pass_wait=60):
    """GET each paper's fullTextXML from Europe PMC into dest (a new or empty directory), request starts >= gap s apart,
    User-Agent batch-client/1.0. Network errors, 429 and 5xx are retried with back-off (`backoff`, seconds before each
    retry); papers still failing get one more round after `second_pass_wait` s. Returns {pmcid: {status, sha256, bytes}}.
    (Dec 9: back-off and the second pass added after Europe PMC 500/503 bursts outlasted three attempts ~1 s apart.)"""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"fetch directory {dest} is not empty; downloads go to a fresh directory")
    dest.mkdir(parents=True, exist_ok=True)
    out, state = {}, {"last": 0.0}
    papers = sorted(set(pmcids))
    for p in papers:
        if not re.fullmatch(r"PMC\d+", p):
            raise ValueError(p)
    for p in papers:
        out[p] = _fetch_one(p, dest, state, gap, timeout, backoff)
        log(f"[nc] fetch {p}: {out[p]['status']}")
    failed = [p for p in papers if out[p]["status"] != "ok" and not (out[p]["status"].startswith("http_4")
                                                                      and out[p]["status"] != "http_429")]
    if failed:
        log(f"[nc] second pass for {len(failed)} paper(s) after {second_pass_wait} s")
        time.sleep(second_pass_wait)
        for p in failed:
            first = out[p]
            out[p] = _fetch_one(p, dest, state, gap, timeout, backoff)
            out[p]["first_pass"] = first["status"]
            log(f"[nc] fetch {p} (second pass): {out[p]['status']}")
    return out


def rebuild(nc_rows, xml_dir, M, min_piece=MIN_PIECE):
    """Rebuild every NC claim's extract prompt from xml_dir/<pmcid>.xml with the vendored code.
    Returns (ok: {claim_id: messages}, report: [{claim_id, pmcid, status, ...}]), status in
    ok | xml_missing | xml_parse_error | unit_not_found | span_error | build_error | prompt_sha_mismatch."""
    xml_dir = Path(xml_dir)
    drugs = M.A.DRUGS                                    # vendored casestudy aliases.py
    report, claims, units, meta = [], {}, {}, {}
    by_paper = {}
    for r in nc_rows:
        by_paper.setdefault(r["pmcid"], []).append(r)
    for pmcid in sorted(by_paper):
        xp = xml_dir / f"{pmcid}.xml"
        info = {"pmcid": pmcid}
        if not xp.exists():
            report += [dict(info, claim_id=r["claim_id"], status="xml_missing") for r in by_paper[pmcid]]
            continue
        xsha = core.sha_file(xp)
        try:
            _, us = M.U.parse_xml(xp)
        except ET.ParseError as e:
            report += [dict(info, claim_id=r["claim_id"], status="xml_parse_error", error=str(e)[:200]) for r in by_paper[pmcid]]
            continue
        ubyid = {u["unit_id"]: u for u in us}
        for r in by_paper[pmcid]:
            base = dict(info, claim_id=r["claim_id"], xml_sha256=xsha, xml_same_as_test=(xsha == r.get("xml_sha256")))
            rec = r["rebuild"]
            u = ubyid.get(rec["unit_id"])
            if u is None:
                report.append(dict(base, status="unit_not_found"))
                continue
            try:
                c = claim_from_record(pmcid, rec, u, drugs, min_piece)
            except (ValueError, KeyError, TypeError) as e:
                report.append(dict(base, status="span_error", error=str(e)[:200]))
                continue
            claims[r["claim_id"]] = c
            units[rec["unit_id"]] = u
            meta[r["claim_id"]] = (base, r["prompt_sha256"])
    ok = {}
    with patched_common(M.C, claims, units, xml_dir):
        for eid in claims:
            base, want = meta[eid]
            try:
                inp = M.BI.build(eid)
                msgs = [{"role": "user", "content": M.BP.render("scope_extract", inp)}]
            except Exception as e:  # noqa: BLE001  (any failure inside the vendored builder excludes the claim, reported)
                report.append(dict(base, status="build_error", error=f"{type(e).__name__}: {str(e)[:200]}"))
                continue
            got = core.prompt_sha(msgs)
            if got == want:
                ok[eid] = msgs
                report.append(dict(base, status="ok"))
            else:
                report.append(dict(base, status="prompt_sha_mismatch", got_sha256=got))
    order = {r["claim_id"]: i for i, r in enumerate(nc_rows)}
    report.sort(key=lambda x: order[x["claim_id"]])
    return ok, report
