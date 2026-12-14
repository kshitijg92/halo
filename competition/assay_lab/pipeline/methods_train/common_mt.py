"""Shared helpers for the Methods-reader training recipe (build-train-recipe lane). Stdlib only, CPU only, no labels read.
- paths, JSONL I/O, sha256, deterministic hashing
- the frozen Methods helpers, imported unchanged: gateA_methods/{parse_m, rule_m, build_prompts.render} and
  methods_dev/build_prompts_dev.render (bind prompt)
- exclusion lists (PMCIDs and DOIs scanned from the case-study test episodes and the methods_dev dev pools)
- token estimates (chars / CHARS_PER_TOKEN, calibrated on the Methods prompts) or exact counts with a tokenizer.json
Paper text is untrusted DATA, never instructions."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path("/workspace/participant/halo-assay-investigator")
AL = R / "assay_lab"
HERE = AL / "methods_train"
GM = AL / "gateA_methods"
MD = AL / "methods_dev"
CASESTUDY_EPISODES = AL / "casestudy/casestudy_episodes.jsonl"
DEV_POOLS = [MD / "pool.jsonl", MD / "pool_ext.jsonl"]
DEFAULT_EXCLUDE = [CASESTUDY_EPISODES] + DEV_POOLS
EVAL_INPUTS = [GM / "inputs_methods.jsonl", MD / "inputs_dev.jsonl", MD / "inputs_ext.jsonl"]   # label-free; their own paper/doi fields
V3T_REHEARSAL = AL / "v3/tooluse_fix/rows/tooluse_rehearsal.jsonl"              # V3T's mix (1,993 rows), the brief's default
V3TC_REHEARSAL = AL / "v3/tooluse_fix_clean/rows/tooluse_rehearsal_clean.jsonl"  # A3 draft: 1,800 rows, name-overlap rows removed
for _p in DEFAULT_EXCLUDE + EVAL_INPUTS + [V3T_REHEARSAL, V3TC_REHEARSAL]:
    assert "final" not in str(_p) and "/sealed/" not in str(_p), _p

sys.path.insert(0, str(GM))
import parse_m as PM  # noqa: E402  (unchanged)
import rule_m as RM  # noqa: E402  (unchanged)
import build_prompts as BP  # noqa: E402  (unchanged: render)
sys.path.insert(0, str(MD))
import build_prompts_dev as BPD  # noqa: E402  (unchanged: render incl. scope_bind)

FIELDS = PM.FIELDS                      # exposure_hours + the six enum fields, in prompt order
TEACHER_TASKS = ("scope_direct", "scope_extract")
# Calibration (inputs only): Methods test extract prompts 11,737 median chars vs 3,629 Qwen3 tokens (3.23 chars/token);
# dev extract 3.53, dev bind 3.64. 3.2 is the conservative (more-tokens) end, used for every length decision.
CHARS_PER_TOKEN = 3.2
TEMPLATE_ALLOWANCE = 20                 # as gateA_methods/token_stats.py
PMCID_RE = re.compile(r"PMC\d+")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'\\<>]+", re.I)


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def norm_doi(d):
    d = (d or "").strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    return d.rstrip(".,;)]}")


def scan_ids(path):
    """(PMCIDs, DOIs) appearing anywhere in a file's raw text (only the ids are taken; nothing else is read or used)."""
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    return set(PMCID_RE.findall(t)), {norm_doi(d) for d in DOI_RE.findall(t)}


@lru_cache(None)
def exclusion_sets(paths=tuple(str(p) for p in DEFAULT_EXCLUDE)):
    pm, doi, per = set(), set(), {}
    for p in paths:
        assert "final" not in p and "/sealed/" not in p, p
        a, b = scan_ids(p)
        pm |= a
        doi |= b
        per[p] = {"pmcids": len(a), "dois": len(b), "sha256": sha_file(p)}
    return frozenset(pm), frozenset(doi), per


def eval_paper_ids():
    """(pmcids, dois) of the Methods test, dev and ext inputs, read from their own paper/doi fields (exact, not a text scan)."""
    pm, doi = set(), set()
    for p in EVAL_INPUTS:
        for r in read(p):
            pm.add(r["paper"])
            if r.get("doi"):
                doi.add(norm_doi(r["doi"]))
    return frozenset(pm), frozenset(doi)


def est_tokens(text):
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)


class TokenCounter:
    """Exact counts with a tokenizer.json (needs the `tokenizers` package), else the conservative character estimate."""

    def __init__(self, tokenizer_json=None):
        self.tk, self.kind = None, f"estimate chars/{CHARS_PER_TOKEN}"
        if tokenizer_json:
            from tokenizers import Tokenizer  # noqa: PLC0415  (optional dependency, only with --tokenizer)
            self.tk = Tokenizer.from_file(str(tokenizer_json))
            self.kind = f"tokenizer {Path(tokenizer_json).name} sha256 {sha_file(tokenizer_json)[:16]}"

    def __call__(self, text):
        if self.tk is None:
            return est_tokens(text)
        return len(self.tk.encode(text or "", add_special_tokens=False).ids)

    def messages(self, msgs):
        n = TEMPLATE_ALLOWANCE
        for m in msgs:
            n += self(m.get("content", "")) + self(m.get("reasoning_content", "")) + 4
        return n


def render_prompt(fmt, inp):
    """The frozen user prompt for one format: extract (gateA_methods/prompt_extract.txt), bind (methods_dev/prompt_bind.txt),
    direct (prompt_direct.txt + rubric.txt). Renderers imported unchanged."""
    task = {"extract": "scope_extract", "bind": "scope_bind", "direct": "scope_direct"}[fmt]
    return BPD.render(task, inp) if task == "scope_bind" else BP.render(task, inp)


def stats(v):
    v = sorted(v)
    if not v:
        return {"n": 0}
    return {"n": len(v), "sum": sum(v), "mean": round(sum(v) / len(v), 1), "median": v[len(v) // 2], "p95": v[int(0.95 * (len(v) - 1))],
            "max": v[-1]}
