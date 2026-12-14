"""W2 wording pipeline: shared paths, guard, protected-text loader and the overlap wrapper.

Protected texts and registry frames are loaded into memory only. Nothing here prints or writes their text.
"""
import ast
import hashlib
import json
import re
import sys

sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/rigor_kit")
sys.path.insert(0, V3 + "/strings")
from pathlib import Path  # noqa: E402

from halo_rigor.checks import leakage  # noqa: E402
import registry  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
AL = ROOT / "assay_lab"
W = Path(V3) / "wording"
RUNS = W / "runs"
QWEN = "Qwen/Qwen3-30B-A3B-Instruct-2507"
OSS = "openai/gpt-oss-120b"
AUTHOR = "nebius:" + QWEN


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def wjl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


# ---------------------------------------------------------------------------------------------------------------
# protected texts (strings/protected_sources.json "readable" list). Returned as [(source, text)], never printed.

def _string_literals(path):
    tree = ast.parse(Path(path).read_text())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.append(n.value)
        elif isinstance(n, ast.JoinedStr):  # f-strings: keep the literal parts joined with a slot marker
            out.append("{x}".join(v.value if isinstance(v, ast.Constant) else "" for v in n.values))
    return out


def _sentence_like(s) -> bool:
    return isinstance(s, str) and len(leakage.tokens(s)) >= 4


def protected_texts():
    """All readable protected texts, with the source each came from. Also reports path mismatches."""
    items, notes = [], []
    d = json.loads((ROOT / "overnight_assay/growth_stage0/design.json").read_text())
    items += [("growth.challenge_wording", t) for t in d["challenge_wording"].values()]
    for r in jl(AL / "growth_paraphrase_dev/data/candidates.jsonl"):
        items += [("growth_paraphrase_dev.candidates", v) for v in r.values() if _sentence_like(v)]
    for r in jl(AL / "growth_paraphrase_dev/data/checked.jsonl"):
        items.append(("growth_paraphrase_dev.checked", r["text"]))
    pub = AL / "growth_paraphrase_dev/data/dev/public.jsonl"
    if pub.exists():
        items += [("growth_paraphrase_dev.dev.public", r["claim"]) for r in jl(pub)]
    else:
        notes.append("growth_paraphrase_dev/data/dev/public.jsonl is missing; used data/dev/paraphrase.jsonl (claim)")
    items += [("growth_paraphrase_dev.dev.paraphrase", r["claim"])
              for r in jl(AL / "growth_paraphrase_dev/data/dev/paraphrase.jsonl")]
    # gen_check.py hard-codes reference sentences (INTENTS and its `frozen` set): protected too.
    items += [("growth_paraphrase_dev.gen_check_literals", s)
              for s in _string_literals(AL / "growth_paraphrase_dev/scripts/gen_check.py") if _sentence_like(s)]
    items += [("cp.templates_dev", s) for s in _string_literals(AL / "cellpainting/code/templates_dev.py")
              if _sentence_like(s)]
    for r in jl(AL / "cellpainting/paraphrase/all_paraphrases.jsonl"):
        items += [("cp.paraphrase", r[k]) for k in ("paraphrase", "original") if _sentence_like(r.get(k))]
    items += [("cp.dev_public", r["claim"]) for r in jl(AL / "cellpainting/cases/dev_public.jsonl")]
    items += [("cp.dev_para_public", r["claim"]) for r in jl(AL / "cellpainting/cases/dev_para_public.jsonl")
              if isinstance(r.get("claim"), str)]
    for p in sorted((AL / "v2/pilot").glob("*_public.jsonl")) + sorted((AL / "v2/sft/ext").glob("*_public.jsonl")):
        items += [("v2." + p.parent.name + "." + p.stem, r["claim"]) for r in jl(p)]
    seen, uniq = set(), []
    for src, t in items:
        k = " ".join(leakage.tokens(t))
        if k and k not in seen:
            seen.add(k)
            uniq.append((src, t))
    return uniq, notes


def registry_frames(exclude_builder="wording"):
    """(id, text, pool, author) of every registry frame not written by W2 (W0 seed + builders' registry.d)."""
    reg = registry.load()
    return [(e["id"], e["text"], e["pool"], e["author"]) for e in reg.values()
            if not e["id"].startswith(exclude_builder + ":")]


# ---------------------------------------------------------------------------------------------------------------
# overlap wrapper around the rigor kit's leakage.overlap

SLOT_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")
NUM_RE = re.compile(r"(?<![A-Za-z])[0-9]+(?:[.,][0-9]+)?")
BRD_RE = re.compile(r"BRD-[A-Z0-9]+(?:-[0-9A-Z]+)*")


def mask(text: str) -> str:
    """Mask slots, compound ids and numbers so a slot mid-sentence does not hide a copied frame."""
    t = SLOT_RE.sub(" SLOTX ", text)
    t = BRD_RE.sub(" SLOTX ", t)
    t = NUM_RE.sub(" NUMX ", t)
    return t


def _flagged(res) -> bool:
    m = res.metrics
    return bool(m["exact_duplicates"] or m["contained_in_a_training_prompt"] or m["near_duplicates"])


def overlap_one(refs: list, text: str, threshold=0.5) -> dict:
    """Both directions for one text vs a reference list, sentence-level settings:
    forward  = text as the eval item vs refs as training (is text contained in / near a ref?)
    reverse  = refs as eval items vs text as the single training row (is a ref contained in the text?)
    max_df=1.0 (no template removal: with few refs the default would drop the shared clauses themselves) and
    min_content=1 (short sentences stay measurable)."""
    if not refs:
        return {"flag": False, "fwd": None, "rev": None}
    rows = [{"text": r, "case_id": i} for i, r in enumerate(refs)]
    fwd = leakage.overlap(rows, [{"text": text, "case_id": "cand"}], train_field="text", eval_field="text",
                          threshold=threshold, max_df=1.0, min_content=1)
    rev = leakage.overlap([{"text": text, "case_id": "cand"}], rows, train_field="text", eval_field="text",
                          threshold=threshold, max_df=1.0, min_content=1)
    best = fwd.tables[0].rows[0] if fwd.tables and fwd.tables[0].rows else None
    return {"flag": _flagged(fwd) or _flagged(rev), "fwd_flag": _flagged(fwd), "rev_flag": _flagged(rev),
            "fwd_containment": best[2] if best else None, "fwd_best_ref": best[5] if best else None,
            "rev_hits": rev.metrics["exact_duplicates"] + rev.metrics["contained_in_a_training_prompt"]
            + rev.metrics["near_duplicates"]}


def gate_shaped(train_texts, eval_texts, threshold=0.5, label=""):
    """The call the W6 gate is expected to make (defaults except threshold). Returns metrics only."""
    tr = [{"text": t, "case_id": f"t{i}"} for i, t in enumerate(train_texts)]
    ev = [{"text": t, "case_id": f"e{i}"} for i, t in enumerate(eval_texts)]
    r = leakage.overlap(tr, ev, train_field="text", eval_field="text", threshold=threshold, label=label)
    keep = ("n_train_unique", "n_eval", "template_shingles_dropped", "exact_duplicates",
            "contained_in_a_training_prompt", "near_duplicates", "too_little_content", "containment_p90",
            "containment_max")
    return {k: r.metrics[k] for k in keep}


def date() -> str:
    import subprocess
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------------------------------------------
# JM-R near-dup rule (DESIGN_V3.md section 1.5, POOL_FILTER_RULE): exact tokens, word-trigram |A&B|/min >= 0.50, or
# difflib ratio >= 0.75, against the 4 growth challenge sentences and the growth dev paraphrase set. Applied on top of
# the rigor-kit check to every W2 pool sentence (coordinator request, 14:45).

def jmr_refs():
    prot, _ = protected_texts()
    return [t for src, t in prot if src.startswith("growth")]


def _tri(toks):
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)} or {tuple(toks)}


def jmr_rule_hit(refs, text):
    import difflib
    a = leakage.tokens(text)
    ta, ja = _tri(a), " ".join(a)
    for r in refs:
        b = leakage.tokens(r)
        if a == b:
            return "exact"
        tb = _tri(b)
        if len(ta & tb) / max(1, min(len(ta), len(tb))) >= 0.5:
            return "trigram"
        if difflib.SequenceMatcher(None, ja, " ".join(b)).ratio() >= 0.75:
            return "difflib"
    return None
