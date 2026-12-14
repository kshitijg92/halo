"""Load the eval data from a local directory or a public Hugging Face dataset, and verify it against methods_eval/DATA.sha256.
Stdlib only, no token. A file whose sha256 differs from the pin is refused (the pin is written by build_eval_data.py)."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import core

PIN = Path(__file__).resolve().parent / "DATA.sha256"


class DataError(RuntimeError):
    pass


def pinned():
    out = {}
    for line in PIN.read_text().splitlines():
        if line.strip():
            h, name = line.split()
            out[name] = h
    assert set(out) == set(core.DATA_FILES), out
    return out


def _hf_get(repo, name, revision, dest, log):
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{base}/datasets/{urllib.parse.quote(repo, safe='/')}/resolve/{urllib.parse.quote(revision, safe='')}/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": core.UA})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        raise DataError(f"HF download failed ({e.code}) for {url}") from e
    (dest / name).write_bytes(b)
    log(f"[data] downloaded {name} ({len(b)} bytes) from {repo}@{revision}")


def resolve(data, cache_dir, revision="main", log=lambda *a: None):
    """data = a local directory holding the DATA_FILES, or an HF dataset id ('owner/name'). Returns the local directory."""
    p = Path(data)
    if p.is_dir():
        return p
    if "/" not in data or data.startswith((".", "/")):
        raise DataError(f"--data {data!r} is neither a directory nor an HF dataset id")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in core.DATA_FILES:
        _hf_get(data, name, revision, cache_dir, log)
    return cache_dir


def load(data_dir, check_pin=True):
    d = Path(data_dir)
    if check_pin:
        for name, h in pinned().items():
            got = core.sha_file(d / name)
            if got != h:
                raise DataError(f"{name}: sha256 {got} != pinned {h} (methods_eval/DATA.sha256)")
    claims = core.read_jsonl(d / "claims.jsonl")
    opens = core.read_jsonl(d / "prompts_open.jsonl")
    ncs = core.read_jsonl(d / "nc_claims.jsonl")
    ids = [c["claim_id"] for c in claims]
    if len(set(ids)) != len(ids):
        raise DataError("duplicate claim_id in claims.jsonl")
    for c in claims:
        if c["matches_reference_conditions"] not in core.WORD_LABEL:
            raise DataError(f"bad label for {c['claim_id']}")
    lic = {c["claim_id"]: c["licence"] for c in claims}
    for r in opens:
        if core.prompt_sha(r["messages"]) != r["sha256"]:
            raise DataError(f"prompts_open.jsonl: sha256 mismatch for {r['claim_id']}")
        if lic.get(r["claim_id"]) not in core.OPEN_LICENCES:
            raise DataError(f"prompts_open.jsonl: {r['claim_id']} is not a CC BY / CC0 claim")
    for r in ncs:
        if lic.get(r["claim_id"]) in core.OPEN_LICENCES or r["claim_id"] not in lic:
            raise DataError(f"nc_claims.jsonl: {r['claim_id']} is not an NC claim of claims.jsonl")
    covered = {r["claim_id"] for r in opens} | {r["claim_id"] for r in ncs}
    if covered != set(ids) or len(opens) + len(ncs) != len(ids):
        raise DataError("prompts_open + nc_claims do not cover claims.jsonl exactly once")
    return {"claims": claims, "open": {r["claim_id"]: r for r in opens}, "nc": ncs,
            "sha256": {n: core.sha_file(d / n) for n in core.DATA_FILES}}


def summary_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
