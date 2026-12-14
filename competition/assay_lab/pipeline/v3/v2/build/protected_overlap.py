"""G1b-style self-check: overlap of every v2 registry string in pool train (slots -> '#') and every rendered episode claim with the
readable protected texts listed in strings/protected_sources.json (normalise NFKC + casefold + digits/slots -> '#', word 5-gram shingles).
Reports, per checked text, containment = share of its 5-grams found in any protected text, and the max containment against a single
protected text. Sealed sources are not opened (W6 compares those by hash).
Usage: python3 -I -B v2/build/protected_overlap.py OUT.json [EPISODES.jsonl ...]"""
import ast
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
ROOT = Path("/workspace/participant/halo-assay-investigator")
V3 = ROOT / "assay_lab/v3"
sys.path.insert(0, str(V3 / "strings"))
import registry as REG  # noqa: E402


def norm(s):
    s = re.sub(r"\{[A-Za-z0-9_]+\}", " # ", s)
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"\d+(\.\d+)?", "#", s)
    return re.findall(r"[#\w]+", s)


def shingles(s, n=5):
    t = norm(s)
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def sentences(obj, out):
    if isinstance(obj, str):
        if len(obj.split()) >= 5:
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            sentences(v, out)
    elif isinstance(obj, list):
        for v in obj:
            sentences(v, out)


def ok_path(p):
    s = str(p).lower()
    return "final" not in Path(s).name and "sealed" not in s


def protected_texts():
    texts = {}
    d = json.loads((ROOT / "overnight_assay/growth_stage0/design.json").read_text())
    out = []
    def cw(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if "wording" in k:
                    sentences(v, out)
                cw(v)
        elif isinstance(o, list):
            for v in o:
                cw(v)
    cw(d)
    texts["growth_challenge"] = out
    out = []
    for line in open(ROOT / "assay_lab/growth_paraphrase_dev/data/candidates.jsonl"):
        sentences(json.loads(line), out)
    texts["growth_candidates"] = out
    texts["growth_dev_paraphrase"] = [json.loads(l).get("claim", "") for l in open(ROOT / "assay_lab/growth_paraphrase_dev/data/dev/paraphrase.jsonl")]
    tree = ast.parse((ROOT / "assay_lab/cellpainting/code/templates_dev.py").read_text())
    texts["cp_templates_dev"] = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value.split()) >= 4]
    out = []
    for line in open(ROOT / "assay_lab/cellpainting/paraphrase/all_paraphrases.jsonl"):
        sentences(json.loads(line), out)
    texts["cp_paraphrases"] = out
    texts["cp_dev_public"] = [json.loads(l).get("claim", "") for l in open(ROOT / "assay_lab/cellpainting/cases/dev_public.jsonl")]
    out = []
    for base in (ROOT / "assay_lab/v2/pilot", ROOT / "assay_lab/v2/sft/ext"):
        for p in [base / "test_public.jsonl"]:   # the protected v2 items are the test + ext test claims (as the W6 gate reads them)
            if not ok_path(p):
                continue
            for line in open(p):
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                c = e.get("claim") or (e.get("public") or {}).get("claim") if isinstance(e, dict) else None
                if isinstance(c, str):
                    out.append(c)
    texts["v2_test_ext"] = out
    return texts


def main(out, paths):
    prot = protected_texts()
    allsh, per = set(), []
    for src, ts in prot.items():
        for t in ts:
            sh = shingles(t)
            if sh:
                per.append((src, sh))
                allsh |= sh
    def score(text):
        sh = shingles(text)
        if not sh:
            return 0.0, 0.0, None
        cont = len(sh & allsh) / len(sh)
        best, bsrc = 0.0, None
        for src, ps in per:
            c = len(sh & ps) / len(sh)
            if c > best:
                best, bsrc = c, src
        return cont, best, bsrc
    reg = REG.load()
    entries = []
    for i, e in sorted(reg.items()):
        if i.startswith("v2:") and e["pool"] == "train":
            cont, best, bsrc = score(e["text"])
            entries.append({"id": i, "kind": e["kind"], "containment": round(cont, 3), "max_single": round(best, 3), "source": bsrc})
    claims = []
    for p in paths:
        for line in open(p):
            ep = json.loads(line)
            cont, best, bsrc = score(ep["public"]["claim"])
            claims.append({"episode_id": ep["episode_id"], "split": ep["split"], "containment": round(cont, 3), "max_single": round(best, 3), "source": bsrc})
    res = {"protected_counts": {k: len(v) for k, v in prot.items()},
           "train_pool_entries": len(entries), "entries_max_single": max(e["max_single"] for e in entries),
           "entries_over_0.5": [e for e in entries if e["max_single"] >= 0.5],
           "entries_top": sorted(entries, key=lambda e: -e["max_single"])[:12],
           "claims": len(claims), "claims_max_single": max((c["max_single"] for c in claims), default=None),
           "claims_over_0.5": sum(1 for c in claims if c["max_single"] >= 0.5),
           "claims_top": sorted(claims, key=lambda c: -c["max_single"])[:8]}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("claims_top",)}, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
