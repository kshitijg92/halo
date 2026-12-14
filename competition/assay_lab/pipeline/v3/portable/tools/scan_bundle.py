"""Prohibited-content scan of the inputs bundle (and, for information, the fetched inputs and the portable code).

Usage: python3 -I -B scan_bundle.py --bundle <inputs_bundle dir> [--src-root <repo root>] [--code <portable dir>] [--out <report.json>]

Probes, built from the V3 ledger and the open held-out set (never from a final or sealed file; paths containing 'final' or 'sealed'
are refused):
  P1 held-out item ids   episode_id, pair_key, hidden.case_id / item_id / pair_id of every record in v3/eval/open/*.jsonl, and the
                         ids keyed in wording/eval_retry.json (all held-out renders)
  P2 eval wording       ids ('wording:<family>:<type>:eval:<n>') and exact texts of the eval pool of the unfiltered
                         strings/registry.d/wording.jsonl (texts matched against every JSON string value)
  P3 held-out units      BRCA lines, labs and CP plate barcodes the ledger (units.json + additions) labels ho_open, ho_sealed,
                         dev_existing, final_existing or banned; CP barcodes under cp_final_barcode_prefixes
  P4 eval compounds      the eval lists of the unfiltered compound_partition.json (13-character Broad core ids)
  P5 final/sealed files  whole-file sha256 of every final/sealed path pinned in PREREG_V3.sha256 and AMENDMENT_V3_A*.sha256 (hash only)
  P6 held-out claims    the claim sentence of every open held-out record whose claim has instance slots (word-level containment)
  P7 tool-use eval       V3T's BFCL-derived eval items (assay_lab/regress/tooluse: main 600, holdout 380): user questions (word-level
                         containment, questions of >= 4 words) and function names (identifier match)
  P7n A2.5 function names (added Dec 6 2026 for V4; AMENDMENT_V3T_A2 A2.5): every offered function name of both tool-use eval sets,
                         plain words included, normalised as re.sub(r"[^a-z0-9]", "", name.lower().split(".")[-1]); matched against
                         every "name": "<value>" field of a file (raw text: plain pairs and the escaped \"name\": \"...\" pairs nested
                         in JSON string values, so tool schemas and tool calls inside message content are found), normalised the same way.
                         Positive control: the V3T rehearsal rows (A2.1: 119 overlapping schemas in 115 rows) must hit.
R  records check         every record of the bundled canon tables and every well of cache_train labelled with the ledger's rules
Text files are searched as text (identifier boundaries); .npz members must be numeric arrays (npy header parsed, no pickle).
Hits are listed per file with counts; 'expected' marks files whose role is to name units (the ledger itself, frozen code)."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
HELD = ("ho_open", "ho_sealed", "dev_existing", "final_existing", "banned")


def guard(p):
    s = str(p).lower()
    if "final" in s or "sealed" in s:
        raise SystemExit(f"refusing to open {p}")
    return p


def rd(p):
    return guard(Path(p)).read_bytes()


def jl(p):
    return [json.loads(x) for x in rd(p).decode().splitlines() if x.strip()]


def a25(name):
    """AMENDMENT_V3T_A2 A2.5 name normalisation (as the V4 portable brief states it)."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().split(".")[-1])


NAME_FIELD = (re.compile(r'"name"\s*:\s*"([^"\\]{1,200})"'), re.compile(r'\\"name\\"\s*:\s*\\"([^"\\]{1,200})\\"'))


def canon(s):
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def probes(src):
    v3 = src / "assay_lab/v3"
    u = json.loads(rd(v3 / "ledger/units.json"))
    for f in sorted((v3 / "ledger/additions").glob("*.json")):
        a = json.loads(rd(f))
        for sec in ("labs", "cp_barcodes", "brca_lines", "line_aliases"):
            u[sec].update(a.get(sec, {}))
    P = {}
    # P1
    ids = {}
    for fam in ("growth", "v2", "kill", "cp"):
        for r in jl(v3 / f"eval/open/{fam}.jsonl"):
            h = r.get("hidden", {})
            for k, v in (("episode_id", r.get("episode_id")), ("pair_key", r.get("pair_key")), ("case_id", h.get("case_id")),
                         ("item_id", h.get("item_id")), ("pair_id", h.get("pair_id"))):
                if isinstance(v, str) and len(v) >= 12:
                    ids[v] = f"open_{fam}.{k}"
                    if "/" in v and len(v.split("/")[-1]) >= 12:
                        ids[v.split("/")[-1]] = f"open_{fam}.{k}"
    for k in json.loads(rd(v3 / "wording/eval_retry.json")):  # every key is a held-out render ('train:<case>' = train-wording render)
        ids[k.split(":")[-1]] = "eval_retry.heldout"
    P["P1_heldout_item_id"] = ids
    # P6: instance-specific claim sentences of the open held-out records (claims whose rendering has slots; slot-free claims are
    # template text shared with the train pool)
    claims = {}
    for fam in ("growth", "v2", "kill", "cp"):
        for r in jl(v3 / f"eval/open/{fam}.jsonl"):
            cr = r.get("claim_render") or {}
            crs = [x for x in (cr if isinstance(cr, list) else [cr]) if isinstance(x, dict)]
            if not any(x.get("slots") or any(isinstance(pt, dict) and pt.get("slots") for pt in x.get("parts") or []) for x in crs):
                continue
            pub = r.get("public", {})
            c = pub.get("claim")
            if not c and "## Claim\n" in str(pub.get("prompt", "")):
                c = pub["prompt"].split("## Claim\n", 1)[1].split("\n", 1)[0]
            if c:
                claims[c] = f"open_{fam}.claim"
    P["P6_heldout_claim"] = claims
    # P7: the V3T tool-use eval items (BFCL-derived main set and holdout set): user questions and function names
    qs, names = {}, {}
    for rel in ("assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl", "assay_lab/regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl"):
        f = src / rel
        if not f.exists():
            continue
        tag = "bfcl_holdout" if "holdout" in rel else "bfcl_main"
        for r in jl(f):
            q = r["messages"][0]["content"]
            if len(q.split()) >= 4:
                qs[q] = tag + ".question"
            for fn in r.get("functions") or []:
                n = fn["name"]
                if "_" in n or "." in n or any(ch.isupper() for ch in n[1:]):  # plain words (gcd, translate, news, ...) are not probed
                    names[n] = tag + ".function"
    P["P7_bfcl_question"] = qs
    P["P7_bfcl_function"] = names
    P["P7n_a25_function"] = {}  # A2.5 normalisation, all names (no plain-word exemption)
    for rel in ("assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl", "assay_lab/regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl"):
        f = src / rel
        if not f.exists():
            raise SystemExit(f"P7n: missing tool-use eval item file {rel}")
        tag = "bfcl_holdout" if "holdout" in rel else "bfcl_main"
        for r in jl(f):
            for fn in r.get("functions") or []:
                k = a25(fn["name"])
                if k:
                    tags = set(P["P7n_a25_function"].get(k, "").split("+")) - {""}
                    P["P7n_a25_function"][k] = "+".join(sorted(tags | {tag}))
    # P2: the eval wording pool of the unfiltered registry.d/wording.jsonl (ids and texts)
    ev_rows = [r for r in jl(v3 / "strings/registry.d/wording.jsonl") if r.get("pool") == "eval"]
    P["P2_eval_wording_id"] = {r["id"]: "eval_wording" for r in ev_rows}
    P["_eval_wording_text"] = {r["text"] for r in ev_rows}
    # P3. Line names that prefix a train-labelled line name are not text-probed: the ledger labels 'MCF10A' (the BRCA LSP line)
    # banned but 'MCF10A (GM)' train, and MCF10A rows of the multi-center labs are labelled by lab (mc_center2-5 = train). Those rows
    # are covered by the structured record check (records_check), which applies the ledger's own label() per record.
    train_names = [l for l, lab in u["brca_lines"].items() if lab == "train"]
    skip = {l for l, lab in u["brca_lines"].items() if lab in HELD
            and any(t != l and t.startswith(l) and not t[len(l)].isalnum() for t in train_names)}
    P["_text_probe_skipped_lines"] = sorted(skip)
    units = {}
    for line, lab in u["brca_lines"].items():
        if lab in HELD and line not in skip:
            units[line] = f"brca_line:{lab}"
    for al, tgt in u["line_aliases"].items():
        if u["brca_lines"].get(tgt) in HELD and tgt not in skip:
            units[al] = f"brca_line:{u['brca_lines'][tgt]}"
    for lab_name, lab in u["labs"].items():
        if lab in HELD:
            units[lab_name] = f"lab:{lab}"
    P["P3_heldout_unit"] = units
    P["_barcodes"] = {b: lab for b, lab in u["cp_barcodes"].items()}
    P["_final_prefixes"] = list(u["cp_final_barcode_prefixes"])
    P["_train_line_canon"] = {canon(l) for l, lab in u["brca_lines"].items() if lab == "train"}
    # P4
    part = json.loads(rd(src / u["cp_compound_partition"]["file"]))
    ev = {c[:13] for k in u["cp_compound_partition"]["eval_keys"] for c in part[k]}
    tr = {c[:13] for k in u["cp_compound_partition"]["train_keys"] for c in part[k]}
    banned = {c[:13] for c in u["cp_compound_partition"]["banned"]}
    assert ev & tr <= banned, ev & tr  # the one compound in both an eval and a train list is banned by the ledger
    P["P4_eval_compound"] = {c: "eval_compound" for c in ev - banned}
    P["P4_eval_compound"].update({c: "banned_compound" for c in banned})
    # P5
    fs = {}
    for f in [v3 / "PREREG_V3.sha256"] + sorted(v3.glob("AMENDMENT_V3_A*.sha256")):
        for ln in rd(f).decode().splitlines():
            parts = ln.split()
            if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]) and ("final" in parts[1].lower() or "sealed" in parts[1].lower()):
                fs[parts[0]] = f"{f.name}"
    P["P5_final_sealed_sha"] = fs
    P["_ledger"] = u
    P["_cmp_label"] = {**{c[:13]: "train" for k in u["cp_compound_partition"]["train_keys"] for c in part[k]},
                       **{c[:13]: "eval_shared" for k in u["cp_compound_partition"]["eval_keys"] for c in part[k]},
                       **{c[:13]: "banned" for c in u["cp_compound_partition"]["banned"]}}
    return P


def records_check(files, P):
    """Label every data record of the bundled tables with the V3 ledger's own rules (ledger.py label(): BRCA rows by line under lab
    brca_lsp, multi-center rows by lab, CP rows by plate barcode and compound core). Counts per label; anything but train/shared is
    reported."""
    u = P["_ledger"]

    def plate_label(b):
        b = str(b)
        if b in u["cp_barcodes"]:
            return u["cp_barcodes"][b]
        return "final_existing" if any(b.startswith(x) for x in u["cp_final_barcode_prefixes"]) else "unknown"

    out = {}
    for rel in ("assay_lab/v3/v2/data/canon_brca.json", "assay_lab/v2/data/canon_brca.json", "assay_lab/v3/v2/data/canon_mc.json",
                "assay_lab/v3/v2/data/canon_cp_train.json", "assay_lab/v3/v2/data/canon_center1.json"):
        f = files / rel
        if not f.exists():
            continue
        c = Counter()
        for r in json.loads(rd(f))["records"]:
            src = r.get("src")
            if src == "brca":
                c["line:" + u["brca_lines"].get(r["line"], "unknown")] += 1
            elif src in ("mc", "center1") or "lab" in r and src != "cp":
                c["lab:" + u["labs"].get(r.get("lab"), "unknown")] += 1
            elif src == "cp":
                c["plate:" + plate_label(r["plate"])] += 1
                c["lab:" + u["labs"].get(r.get("lab"), "unknown")] += 1
                if r.get("role") == "treatment":
                    c["compound:" + P["_cmp_label"].get(str(r.get("broad"))[:13], "unknown")] += 1
            else:
                c["unrecognised_record"] += 1
        out[rel] = dict(sorted(c.items()))
    f = files / "assay_lab/cellpainting/data/cache_train.json"
    if f.exists():
        c = Counter()
        for pl in json.loads(rd(f))["plates"]:
            m = pl["meta"]
            for plate, bs, pt in zip(m["Metadata_Plate"], m["Metadata_broad_sample"], m["Metadata_pert_type"]):
                c["plate:" + plate_label(plate)] += 1
                if pt in ("trt", "excluded"):
                    c[f"well:{pt}:compound:" + P["_cmp_label"].get(str(bs)[:13], "unknown")] += 1
                else:
                    c[f"well:{pt}"] += 1
        out["assay_lab/cellpainting/data/cache_train.json"] = dict(sorted(c.items()))
    return out


WORD = re.compile(r"[^\W_]+(?:[.'%][^\W_]+)*%?", re.UNICODE)
K = 6


def shingles(words):
    return {tuple(words)} if len(words) < K else {tuple(words[i:i + K]) for i in range(len(words) - K + 1)}


def claim_index(claims):
    idx, need = defaultdict(set), {}
    for j, c in enumerate(claims):
        sh = shingles(WORD.findall(c.lower()))
        need[j] = len(sh)
        for x in sh:
            idx[x].add(j)
    return idx, need


def find_claims(ci, claims, text):
    """Claims whose every 6-word shingle occurs in the text (word-level containment, case-insensitive)."""
    idx, need = ci
    words = WORD.findall(text.lower())
    got = defaultdict(set)
    for L in sorted({len(x) for x in idx}):
        for i in range(len(words) - L + 1):
            t = tuple(words[i:i + L])
            for j in idx.get(t, ()):
                got[j].add(t)
    return [claims[j] for j, sh in got.items() if len(sh) == need[j]]


def json_strings(text, suffix):
    docs = [json.loads(x) for x in text.splitlines() if x.strip()] if suffix == ".jsonl" else [json.loads(text)]
    stack = docs
    while stack:
        x = stack.pop()
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)


TOK = (re.compile(r"[A-Za-z0-9]+"), re.compile(r"[A-Za-z0-9_]+"))


def regex_for(names):
    """Fast matcher: names made of [A-Za-z0-9_] are looked up per token (set membership); the few others (with '-', ' ', '/', '(')
    go into one small alternation regex with identifier boundaries."""
    names = {n for n in names if n}
    plain = {n for n in names if re.fullmatch(r"[A-Za-z0-9_]+", n)}
    other = sorted(map(re.escape, names - plain), key=len, reverse=True)
    rx = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(other) + r")(?![A-Za-z0-9])") if other else None
    return plain, rx


def find(matcher, text):
    plain, rx = matcher
    seen = []
    for t in TOK:
        for m in t.finditer(text):
            if m.group(0) in plain:
                seen.append((m.start(), m.group(0)))
    out = [n for _, n in sorted(set(seen))]
    if rx:
        out += [m.group(1) for m in rx.finditer(text)]
    return out


def scan_file(p, data, P, R):
    hits = defaultdict(Counter)
    h = hashlib.sha256(data).hexdigest()
    if h in P["P5_final_sealed_sha"]:
        hits["P5_final_sealed_sha"][h] += 1
    if p.suffix == ".npz":
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                head = z.open(n).read(256)
                assert head[:6] == b"\x93NUMPY", n
                hl = int.from_bytes(head[8:10], "little")
                hd = head[10:10 + hl].decode("latin1")
                if "'descr': '<f4'" not in hd and "'descr': '<f8'" not in hd:
                    hits["npz_non_numeric_member"][n] += 1
        return hits, {"type": "npz", "members_numeric": not hits.get("npz_non_numeric_member")}
    text = data.decode("utf-8", "replace")
    for m in re.finditer(r'wording:[^"\s]*?:eval:\d+', text):
        hits["P2_eval_wording_id"]["eval_wording|" + m.group(0)] += 1
    if p.suffix in (".json", ".jsonl"):
        for v in json_strings(text, p.suffix):
            if v in P["_eval_wording_text"]:
                hits["P2_eval_wording_text"][v[:60]] += 1
    # claims: JSON files are searched in their decoded string values (escapes like \\n or \\u00b5 undone), others as text
    ctext = "\n".join(json_strings(text, p.suffix)) if p.suffix in (".json", ".jsonl") else text
    for c in find_claims(R["P6"], R["P6_list"], ctext):
        hits["P6_heldout_claim"][P["P6_heldout_claim"][c] + "|" + c[:80]] += 1
    for c in find_claims(R["P7q"], R["P7q_list"], ctext):
        hits["P7_bfcl_question"][P["P7_bfcl_question"][c] + "|" + c[:80]] += 1
    for key in ("P1_heldout_item_id", "P3_heldout_unit", "P7_bfcl_function"):
        for n in find(R[key], text):
            hits[key][P[key][n] + "|" + n] += 1
    for rx in NAME_FIELD:  # raw text only: top-level "name": "x" pairs and the escaped ones nested in JSON string values (no double count)
        for m in rx.finditer(text):
            k = a25(m.group(1))
            if k in P["P7n_a25_function"]:
                hits["P7n_a25_function"][P["P7n_a25_function"][k] + "|" + k] += 1
    for m in re.finditer(r"(?<![A-Za-z0-9])(BRD-[A-Z]\d{8})", text):
        lab = P["P4_eval_compound"].get(m.group(1))
        if lab:
            hits["P4_eval_compound"][lab + "|" + m.group(1)] += 1
    for m in re.finditer(r"(?<![A-Za-z0-9])(BR\d{8}[AB]?)(?![A-Za-z0-9])", text):
        b = m.group(1)
        lab = P["_barcodes"].get(b) or P["_barcodes"].get(b[:10])
        if lab is None and any(b.startswith(x) for x in P["_final_prefixes"]):
            lab = "final_existing(prefix)"
        if lab in HELD or lab == "final_existing(prefix)":
            hits["P3_heldout_unit"][f"cp_barcode:{lab}|{b}"] += 1
    return hits, {"type": "text"}


EXPECTED = {  # files whose role is to name units or hold source data; hits there are described, not leaks of items
    "assay_lab/v3/ledger/units.json": "the unit ledger: names every unit and its label (that is how the train chain refuses held-out units)",
    "assay_lab/v3/ledger/additions/cp_new_plates.json": "ledger addition: labels the D6 CP plates (names only)",
    "overnight_assay/protocol.json": "growth Stage-0 protocol: the BRCA line split (names only; the growth env refuses non-train lines)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--src-root", default=str(PORT.parents[2]))
    ap.add_argument("--code", default=str(PORT), help="portable copy to scan as 'code' (code/, tools/, PATCH.diff, ...; its "
                    "inputs_bundle/ is skipped)")
    ap.add_argument("--out")
    a = ap.parse_args()
    src, bundle = Path(a.src_root), Path(a.bundle)
    P = probes(src)
    R = {k: regex_for(P[k]) for k in ("P1_heldout_item_id", "P3_heldout_unit", "P7_bfcl_function")}
    R["P7q_list"] = sorted(P["P7_bfcl_question"])
    R["P7q"] = claim_index(R["P7q_list"])
    R["P6_list"] = sorted(P["P6_heldout_claim"])
    R["P6"] = claim_index(R["P6_list"])
    fetched = {ln.split("\t")[0] for ln in rd(bundle / "FETCH.tsv").decode().splitlines() if ln and not ln.startswith("#")}
    report = {"probes": {k: len(v) for k, v in P.items() if k.startswith("P")}, "bundled": {}, "fetched": {}, "code": {}}
    groups = [("bundled", bundle / "files", lambda rel: rel not in fetched), ("fetched", bundle / "files", lambda rel: rel in fetched),
              ("code", Path(a.code), lambda rel: not rel.startswith("inputs_bundle/") and "__pycache__" not in rel)]
    for name, base, sel in groups:
        for p in sorted(base.rglob("*")):
            rel = str(p.relative_to(base))
            if not p.is_file() or not sel(rel):
                continue
            hits, info = scan_file(p, rd(p), P, R)
            rec = {"bytes": p.stat().st_size, **info,
                   "hits": {k: {"total": sum(c.values()), "distinct": len(c), "top": dict(c.most_common(6))} for k, c in hits.items()}}
            if rel in EXPECTED:
                rec["expected"] = EXPECTED[rel]
            report[name][rel] = rec
    summ = {}
    for name in ("bundled", "fetched", "code"):
        tot = Counter()
        for rel, rec in report[name].items():
            for k, v in rec["hits"].items():
                tot[k] += v["total"]
        summ[name] = {"files": len(report[name]), "bytes": sum(r["bytes"] for r in report[name].values()), "hits_by_probe": dict(tot),
                      "files_with_hits": sorted(rel for rel, r in report[name].items() if r["hits"])}
    report["summary"] = summ
    report["records_by_ledger_label"] = records_check(bundle / "files", P)
    report["text_probe_skipped_lines"] = P["_text_probe_skipped_lines"]
    out = json.dumps(report, indent=1) + "\n"
    if a.out:
        Path(guard(a.out)).write_text(out)
    print(json.dumps(report["probes"]), "text probes skip lines", P["_text_probe_skipped_lines"])
    for rel, c in report["records_by_ledger_label"].items():
        print("records", rel, c)
    for name in ("bundled", "fetched", "code"):
        s = summ[name]
        print(f"{name}: {s['files']} files, {s['bytes']} bytes, hits {s['hits_by_probe']}")
        for rel in s["files_with_hits"]:
            r = report[name][rel]
            print("   ", rel, {k: (v["total"], v["distinct"]) for k, v in r["hits"].items()}, "(expected)" if "expected" in r else "")


if __name__ == "__main__":
    main()
