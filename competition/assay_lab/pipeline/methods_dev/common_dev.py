"""Shared helpers for the non-eval Methods-reading dev set (PREREG_DEV.md). Stdlib only, CPU only, no labels read.
- paths and seeds; JSONL I/O; the dev id (sha256 of a 'dev' seed + paper|unit|line|drug)
- the 95 test PMCIDs (any 'PMC<digits>' anywhere in casestudy_episodes.jsonl; only the ids are taken, nothing else is used)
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
HERE = AL / "methods_dev"
GM = AL / "gateA_methods"
CS = AL / "casestudy"
CSCODE = CS / "code"
EPISODES = CS / "casestudy_episodes.jsonl"
CLAIMS = CS / "work/claims.jsonl"
UNITS = CS / "work/units.jsonl"
PAPERS = CS / "work/papers.jsonl"
VETO = CS / "VETO.json"
FULLTEXT = CS / "raw/europepmc/fulltext"
SEED = 20261208          # dev id / cap order / split order (distinct from the case study's 20261206)
BASE_SEED = 20261214     # Qwen3-8B sampling seed (as the Methods test)
BOOT_SEED, BOOT_B = 20261209, 10000
DEV_TARGET = 250         # brief: about 250 dev claims from about 60-80 papers
CAP_PER_PAPER = 6
for _p in (EPISODES, CLAIMS, UNITS, PAPERS, VETO, FULLTEXT, HERE):
    assert "final" not in str(_p) and "/sealed/" not in str(_p)


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def alnum(s):
    """Upper-case letters and digits only (case- and punctuation-insensitive matching)."""
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def dev_id(paper, unit_id, line_key, drug_key):
    return h("dev", SEED, paper, unit_id, line_key, drug_key)[:24]


@lru_cache(None)
def test_pmcids():
    """Every PMCID that appears anywhere in the test episode file (raw text scan)."""
    ids = set(re.findall(r"PMC\d+", EPISODES.read_text(encoding="utf-8")))
    assert len(ids) == 95, len(ids)
    return frozenset(ids)
