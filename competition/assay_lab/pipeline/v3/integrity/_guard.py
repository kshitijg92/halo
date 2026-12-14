"""Integrity-check guard (read-only task). Installs an audit hook that refuses:
  * any open of a path containing 'final', '/sealed/', the V3 training-log dir, model-output/result dirs, or off-limits areas;
  * any write/append/create outside assay_lab/v3/integrity/.
Call install() after heavy imports (numpy etc.) so library files are not checked."""
import os
import sys

ROOT = "/workspace/participant/halo-assay-investigator"
OUT = ROOT + "/assay_lab/v3/integrity"
BAN = ("final", "/sealed/", "/v3/train/logs", "/v3/results/", "oracle_replay", "overnight_assay", "day1_tests",
       "/.claude", "/.codex", "/deephaul", "_RESULTS", "/v2/out/", "/v2/audit/", "/v2/logs/", "/v2/sft/out/", "/v2/sft/logs/",
       "/v2/sft/ext_audit/", "/v2/kill/out/", "/v2/kill/audit/", "/v2/kill/logs/", "canon_cp.json", "cache_dev.pkl")
REFUSED = []


def _hook(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.path.realpath(os.fsdecode(args[0]))
    mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
    flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
    writing = any(c in mode for c in "wax+") or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
    if writing and not (p.startswith(OUT + "/") or p == OUT):
        REFUSED.append(p)
        raise PermissionError(f"integrity guard (write outside integrity/): {p}")
    if not p.startswith(OUT + "/") and any(b in p for b in BAN):
        REFUSED.append(p)
        raise PermissionError(f"integrity guard: {p}")


_installed = False


def install():
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
