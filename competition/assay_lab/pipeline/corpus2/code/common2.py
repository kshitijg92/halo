"""corpus2 shared helpers: paths, JSONL I/O, hashing, the test-paper exclusion sets, ledger-line matching. Stdlib only.
Test papers: every 'PMC<digits>' anywhere in casestudy_episodes.jsonl (raw regex scan; only the ids are taken, asserted 95), and
their DOIs: the DOI field of those PMCIDs in casestudy/work/papers.jsonl plus any DOI-shaped string in the episodes file (regex
only). Nothing else from either file is read or kept."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/casestudy/code")
import csguard  # noqa: E402

csguard.install()
from aliases import EXCLUDED_LINES  # noqa: E402

AL = Path("/workspace/participant/halo-assay-investigator/assay_lab")
C2 = AL / "corpus2"
CS = AL / "casestudy"
EPISODES = CS / "casestudy_episodes.jsonl"
CS_PAPERS = CS / "work/papers.jsonl"
CS_FULLTEXT = CS / "raw/europepmc/fulltext"
FULLTEXT = C2 / "fulltext/xml"
SEED = 20261208
for _p in (EPISODES, CS_PAPERS, CS_FULLTEXT, FULLTEXT):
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


def date_now():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


def alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def norm_doi(d):
    d = (d or "").strip().lower()
    d = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", d)
    return d.rstrip(".")


@lru_cache(None)
def test_pmcids():
    ids = set(re.findall(r"PMC\d+", EPISODES.read_text(encoding="utf-8")))
    assert len(ids) == 95, len(ids)
    return frozenset(ids)


@lru_cache(None)
def test_dois():
    t = test_pmcids()
    out = set()
    for p in read(CS_PAPERS):
        if p.get("paper") in t or p.get("pmcid") in t:
            if p.get("doi"):
                out.add(norm_doi(p["doi"]))
    for d in re.findall(r"\b10\.\d{4,9}/[^\s\"\\,;]+", EPISODES.read_text(encoding="utf-8")):
        out.add(norm_doi(d))
    out.discard("")
    return frozenset(out)


def is_test(pmcid=None, doi=None):
    if pmcid and pmcid in test_pmcids():
        return "test_pmcid"
    if doi and norm_doi(doi) in test_dois():
        return "test_doi"
    return None


LEDGER_ALIASES = {alnum(a): ln for ln, als in EXCLUDED_LINES.items() for a in als + [ln.split("/")[0]]}


def ledger_of_name(name):
    """The methods_dev/pool.py rule: an alias of a ledger line (alnum, case- and punctuation-insensitive) equal to or contained in
    the name. Returns the ledger line or None."""
    k = alnum(name)
    if not k:
        return None
    for a, ln in LEDGER_ALIASES.items():
        if a and a in k:
            return ln
    return None
