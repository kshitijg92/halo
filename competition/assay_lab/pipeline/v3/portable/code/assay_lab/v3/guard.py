"""V3 path guard. Import and call install() first in every V3 generator, gate and builder script.

Refuses (raises PermissionError on) any Python-level open of a deny-listed path: sealed final data, the CP final
template code, the new V3 sealed set outside the seal step, JM-R (live lane), ~/.claude, ~/.modal.toml, deephaul.
It cannot see subprocesses: builders must not shell out to read files (cat/head/grep) in deny-listed places.
"""
import fnmatch
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # PORTABLE (path): <root>/assay_lab/v3/guard.py
HOME = os.path.expanduser("~")  # PORTABLE (path)
V3 = ROOT + "/assay_lab/v3"

DENY = [
    # sealed existing finals (data, cases, splits, sources)
    ROOT + "/assay_lab/cellpainting/data/*final*",
    ROOT + "/assay_lab/cellpainting/cases/*final*",
    ROOT + "/assay_lab/cellpainting/downloads/pilot/*",
    ROOT + "/overnight_assay/growth_stage0/final/*",
    "*/Screen20256*", "*/Screen20257*", "*/Screen20258*",
    "*/final_*",
    # CP final templates: builders never open; only the G1b sealed subprocess via sealed_access()
    ROOT + "/assay_lab/cellpainting/code/templates_final.py",
    # CP dev data that must never feed V3 training builds
    ROOT + "/assay_lab/v2/data/canon_cp.json",
    ROOT + "/assay_lab/cellpainting/data/cache_dev.pkl",
    # the new V3 sealed set: only the seal step and the single final run
    V3 + "/sealed/*",
    # live lanes and private areas
    ROOT + "/assay_lab/jmr/*",
    HOME + "/.claude/*", HOME + "/.modal.toml", HOME + "/deephaul*",
]

_installed = False
_exempt: set = set()
_refusals = 0
_LOG = V3 + "/gate/guard_refusals.jsonl"


def _norm(path) -> str | None:
    if isinstance(path, int):
        return None
    try:
        p = os.fsdecode(path)
    except TypeError:
        return None
    return os.path.realpath(os.path.abspath(p))


def denied(path) -> str | None:
    """Return the matching deny pattern for a path, or None. Exempted paths return None."""
    p = _norm(path)
    if p is None or p in _exempt:
        return None
    for pat in DENY:
        if fnmatch.fnmatchcase(p, pat):
            return pat
    return None


def _record(p, pat):
    global _refusals
    _refusals += 1
    try:
        os.makedirs(os.path.dirname(_LOG), exist_ok=True)
        with _raw_open(_LOG, "a") as f:
            f.write(json.dumps({"t": time.time(), "path": p, "pattern": pat, "argv": sys.argv[:2]}) + "\n")
    except Exception:
        pass


_raw_open = open


def _hook(event, args):
    if event == "open" and args:
        pat = denied(args[0])
        if pat is not None:
            p = _norm(args[0])
            if p != _LOG:
                _record(p, pat)
                raise PermissionError(f"V3 guard: {p} matches deny pattern {pat}")


def install():
    """Idempotent. Call before reading any data."""
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True


def refusals() -> int:
    return _refusals


class sealed_access:
    """Temporarily exempt specific absolute paths (seal step, G1b sealed subprocess, the single final run).
    Every use is logged with its purpose to gate/sealed_access.log. Callers must print counts only."""

    def __init__(self, paths, purpose: str):
        self.paths = {_norm(p) for p in paths}
        self.purpose = purpose

    def __enter__(self):
        _exempt.update(self.paths)
        os.makedirs(V3 + "/gate", exist_ok=True)
        with _raw_open(V3 + "/gate/sealed_access.log", "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "purpose": self.purpose,
                                "paths": sorted(self.paths), "argv": sys.argv[:2]}) + "\n")
        return self

    def __exit__(self, *exc):
        _exempt.difference_update(self.paths)
        return False
