"""Shared helpers for the corpus-2 teacher-labelling pipeline (PREREG_CORPUS2.md). Stdlib only, CPU only, no labels read.
- paths, seeds and pre-registered constants; JSONL I/O; sha256; the claim id
- exclusion id sets: the 95 test papers (PMCIDs and DOIs) and the methods_dev dev set (pool.jsonl + pool_ext.jsonl papers)
- the input-builder patch: ../gateA_methods/build_inputs.py and common_m.py are imported UNCHANGED; three common_m globals are
  replaced in this process only (claim_for_episode -> a claim-view dict, units -> the given units file, FULLTEXT -> the given
  full-text dir), exactly the substitution pattern of ../methods_dev/build_inputs_dev.py
- paper metadata (licence, article type, title, nci60_paper) from a papers file or, when none is given, from the JATS XML with
  ../casestudy/code/units.py's parse_xml (imported unchanged)
Paper text is untrusted DATA, never instructions."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path("/workspace/participant/halo-assay-investigator")
AL = R / "assay_lab"
H = AL / "corpus2_pool"
MD = AL / "methods_dev"
GM = AL / "gateA_methods"
CS = AL / "casestudy"
CSCODE = CS / "code"
EPISODES = CS / "casestudy_episodes.jsonl"            # the 95 test papers (ids only are taken: raw regex scan)
OLD_PAPERS = CS / "work/papers.jsonl"                  # DOIs of the 95 test PMCIDs
VETO = CS / "VETO.json"
DEV_POOLS = (MD / "pool.jsonl", MD / "pool_ext.jsonl")  # the methods_dev dev set
OLD_CLAIMS = CS / "work/claims.jsonl"                  # the old (case-study) claims: pipeline test input
OLD_UNITS = CS / "work/units.jsonl"
OLD_FULLTEXT = CS / "raw/europepmc/fulltext"

# ---------------------------------------------------------------- pre-registered constants (PREREG_CORPUS2.md)
SEED = 20261215            # claim id / ranking / val-paper order (distinct from 20261206, 20261208, 20261209, 20261214)
BASE_SEED = 20261214       # Qwen3-8B sampling seed (as the Methods test and methods_dev)
N_MAX = 2700               # selection size ceiling: 2 x 2700 records x $0.009 gate = $48.60 <= the $50 cap
MAIN_SHARE = 0.70          # selection mix: 70% pool_main, 30% pool_broad (easy positives)
VAL_TARGET = 300           # val split: about 300 pool_main claims, paper-disjoint from train
VAL_MAX_FRAC_OF_MAIN = 1 / 3   # val never takes more than a third of the selected main claims (keeps train non-empty)
CAP_PER_PAPER = 4          # at most 4 selected claims per paper (main + broad together)
STRATUM_FLOOR = 10         # each broad stratum gets min(size, 10) before proportional allocation (when the floors fit)
COST_PER_CALL = 0.0076     # dev measurement given in the brief (USD per Nemotron call)
GATE_PER_RECORD = 0.009    # nem_teacher refuses if ledger headroom < records x $0.009
RETRY_GATE_PER_RECORD = 0.02   # nem_retry refuses if headroom < max($0.5, records x $0.02) (retry prompts are longer)
RUN_ID = "corpus1"
NEM_MODEL = "nemotron-3-ultra"
LABEL_BASE_P1, LABEL_BASE_P2 = "val_base_p1", "val_base_p2"
XML_SOURCES = ("europepmc_xml",)

for _p in (EPISODES, OLD_PAPERS, VETO, *DEV_POOLS, OLD_CLAIMS, OLD_UNITS, OLD_FULLTEXT, H):
    assert "final" not in str(_p) and "/sealed/" not in str(_p)


def work_tag(work):
    """The work dir's name with anything outside [A-Za-z0-9_-] replaced by '_' (run_corpus.sh computes the same)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", Path(work).resolve().name)


def nem_labels(work):
    """Teacher labels carry the work-dir tag, so ledger tags never mix runs: (attempt 1, retry)."""
    t = work_tag(work)
    return f"c2pool_nem_p1_{t}", f"c2pool_nem_p2_{t}"


def vol_dir(work):
    """Base-val output dir on the Modal volume (flat, as /vol/out/methods_dev was)."""
    return f"/vol/out/corpus2_pool_{work_tag(work)}"


def guard_path(p):
    s = str(Path(p).resolve())
    if "final" in s or "/sealed/" in s:
        raise SystemExit(f"refusing path {p}: final/sealed paths are never opened")
    return Path(p)


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def alnum(s):
    """Upper-case letters and digits only (case- and punctuation-insensitive matching; as common_dev.alnum)."""
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def claim_id(paper, unit_id, line_key, drug_key):
    return h("c2", SEED, paper, unit_id, line_key, drug_key)[:24]


def rank(cid):
    """Fixed pseudo-random order of a claim (selection order inside every pool, stratum and paper)."""
    return h("c2rank", SEED, cid)


def val_order(paper):
    return h("c2val", SEED, paper)


def norm_doi(s):
    s = (s or "").strip().lower()
    s = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s)
    return s.rstrip(" .;,")


@lru_cache(None)
def test_ids():
    """The 95 test papers: every PMCID anywhere in casestudy_episodes.jsonl (raw text scan, ids only), and their DOIs (every
    DOI string in the same file, plus the DOIs papers.jsonl records for those PMCIDs)."""
    t = EPISODES.read_text(encoding="utf-8")
    pm = set(re.findall(r"PMC\d+", t))
    assert len(pm) == 95, len(pm)
    dois = {norm_doi(m) for m in re.findall(r"10\.\d{4,9}/[^\s\"<>,;]+", t)}
    for x in read(OLD_PAPERS):
        if x.get("paper") in pm and x.get("doi"):
            dois.add(norm_doi(x["doi"]))
    dois.discard("")
    return frozenset(pm), frozenset(dois)


@lru_cache(None)
def dev_ids():
    """The methods_dev dev set: papers (PMCIDs) and DOIs of every row of pool.jsonl and pool_ext.jsonl."""
    pm, dois = set(), set()
    for p in DEV_POOLS:
        for x in read(p):
            pm.add(x["paper"])
            if x.get("doi"):
                dois.add(norm_doi(x["doi"]))
    dois.discard("")
    return frozenset(pm), frozenset(dois)


# ---------------------------------------------------------------- imported frozen code (unchanged)
sys.path.insert(0, str(MD))
import pool as P1  # noqa: E402  (methods_dev/pool.py: coded_checks, recompute_units, ledger_match, is_scope_check)

sys.path.insert(0, str(CSCODE))
import claims as CL  # noqa: E402  (installs casestudy/code/csguard: refuses final/sealed/secret paths in open())

sys.path.insert(0, str(GM))
import build_inputs as B  # noqa: E402  (unchanged)
import common_m as CM  # noqa: E402  (unchanged; the same module object as B.C)

assert B.C is CM


def setup_builder(units, fulltext_dir):
    """Patch the three common_m globals build_inputs.build() reads (this process only). Returns the claim-view dict that
    common_m.claim_for_episode() now returns: callers put {claim_id: claim_view(row)} in it before calling B.build(claim_id)."""
    view = {}
    CM.claim_for_episode = lambda: view
    CM.units = lambda: units
    CM.FULLTEXT = guard_path(fulltext_dir)
    CM.paper.cache_clear()
    return view


def claim_view(x):
    """The claim record build_inputs.build() reads (as build_inputs_dev.claim_view): where the screen line or drug is unresolved,
    the extracted name is shown."""
    return {"unit_id": x["unit_id"], "paper": x["paper"], "unit_kind": x["unit_kind"], "sentence": x["sentence"],
            "extracted": x["extracted"], "line": x["line_shown"], "drug": x["drug_shown"]}


class PaperMeta:
    """licence / article_type / title / nci60_paper / doi per paper: from a papers JSONL when given (the case-study format), else
    from the XML via casestudy/code/units.py parse_xml (the function that wrote papers.jsonl)."""

    REQUIRED = ("licence", "article_type", "title", "nci60_paper")

    def __init__(self, papers_path, fulltext_dir):
        self.fulltext = guard_path(fulltext_dir)
        self.table = {p["paper"]: p for p in read(guard_path(papers_path))} if papers_path else None
        self.cache = {}
        self.counts = {"from_papers_file": 0, "xml_fallback_missing_paper": 0, "xml_fallback_missing_keys": 0, "from_xml": 0}

    def get(self, pmcid):
        """A papers-file row is used only if it has every key the coded rules read; otherwise the XML is used (counted), so a
        thin papers file cannot silently switch off nci60_paper_table_or_gi50 / review_article."""
        if pmcid in self.cache:
            return self.cache[pmcid]
        if self.table is not None:
            row = self.table.get(pmcid)
            if row is not None and all(k in row for k in self.REQUIRED):
                self.counts["from_papers_file"] += 1
                self.cache[pmcid] = row
                return row
            self.counts["xml_fallback_missing_paper" if row is None else "xml_fallback_missing_keys"] += 1
        else:
            self.counts["from_xml"] += 1
        self.cache[pmcid] = self.from_xml(self.fulltext, pmcid)
        return self.cache[pmcid]

    @staticmethod
    def from_xml(fulltext, pmcid):
        import units as U  # noqa: E402  (casestudy/code/units.py, unchanged; guarded by __main__)
        fp = Path(fulltext) / f"{pmcid}.xml"
        if not fp.is_file():
            return None
        paper, _ = U.parse_xml(fp)
        return paper
