"""Pre-registration lock and verify.

``lock`` hashes a pre-registration file (and any files it pins, such as the scorer)
and records the machine's real clock time. ``verify`` re-hashes, checks every results
file is newer than the lock, and flags edits made after results existed.

``verify`` also accepts the ``sha256sum``-style sidecars many projects already keep
(``<hash>  <path>`` lines). For those, the lock time is read from a ``(hashed <ISO time>)``
comment if present, else taken from the sidecar's mtime, which is a weaker proxy.

It also reads the clock time a document states about itself in its first lines
(``Written 2026-12-04 ~02:05 PST``). A stated time later than the lock is impossible
for a correctly dated document: it means times written inside documents are
estimates and must not be used to order events.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from pathlib import Path

from .. import BRAND, __version__
from ..core import Result
from ..io import guard, is_sealed, iter_files, sha256_file

TZ_OFFSETS = {"PST": -8, "PDT": -7, "UTC": 0, "GMT": 0, "Z": 0, "CET": 1, "CEST": 2, "EST": -5, "EDT": -4}

STATED_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})"
    r"(?:[T ,]|,\s)*(?:(?:about|around|at|~)\s*)*"
    r"(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?"
    r"(?:\s*(?P<tz>[+-]\d{2}:?\d{2}|PST|PDT|UTC|GMT|CET|CEST|EST|EDT|Z\b))?"
)


def now_local() -> dt.datetime:
    return dt.datetime.now().astimezone()


def _tz(name: str | None, default: dt.tzinfo) -> dt.tzinfo:
    if not name:
        return default
    if name in TZ_OFFSETS:
        return dt.timezone(dt.timedelta(hours=TZ_OFFSETS[name]))
    sign = 1 if name[0] == "+" else -1
    hh, mm = name[1:3], name[-2:]
    return dt.timezone(sign * dt.timedelta(hours=int(hh), minutes=int(mm)))


def stated_time(path: str | Path, header_lines: int = 8, default_tz: dt.tzinfo | None = None) -> tuple | None:
    """First date-plus-clock-time the document states in its first lines, as (datetime, matched text)."""
    default_tz = default_tz or now_local().tzinfo
    with guard(path).open(encoding="utf-8") as fh:
        for _ in range(header_lines):
            line = fh.readline()
            if not line:
                break
            m = STATED_RE.search(line)
            if m:
                d = dt.date.fromisoformat(m.group("date"))
                t = dt.datetime(d.year, d.month, d.day, int(m.group("h")), int(m.group("m")), int(m.group("s") or 0),
                                tzinfo=_tz(m.group("tz"), default_tz))
                return t, m.group(0).strip()
    return None


def _mtime(p: Path) -> dt.datetime:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).astimezone()


# ---------------------------------------------------------------------------
# lock


def lock(prereg: str, lock_path: str | None = None, pins: list | None = None, force: bool = False, note: str = "") -> Result:
    p = guard(Path(prereg))
    lock_path = Path(lock_path or str(p) + ".lock.json")
    res = Result("prereg.lock", f"Pre-registration lock: {p.name}")
    if lock_path.exists() and not force:
        res.add("PREREG_LOCK_EXISTS", "high", f"{lock_path} already exists; a lock is written once. Amend with a new file and lock that.")
        return res
    t = time.time()
    when = dt.datetime.fromtimestamp(t).astimezone()
    entries = [{"path": str(p.resolve()), "sha256": sha256_file(p), "size": p.stat().st_size, "role": "prereg"}]
    for q in pins or []:
        q = guard(Path(q))
        entries.append({"path": str(q.resolve()), "sha256": sha256_file(q), "size": q.stat().st_size, "role": "pin"})
    record = {
        "tool": BRAND, "version": __version__, "kind": "prereg-lock",
        "locked_at": when.isoformat(timespec="seconds"), "locked_at_epoch": t,
        "clock": "time.time() on the machine that ran lock (not a time written inside any document)",
        "files": entries, "note": note,
    }
    lock_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    res.inputs = {"prereg": str(p), "lock": str(lock_path)}
    res.metrics = {"locked_at": record["locked_at"], "files": [{k: e[k] for k in ("path", "sha256", "role")} for e in entries]}
    st = stated_time(p)
    if st and st[0] > when + dt.timedelta(minutes=5):
        res.add("PREREG_STATED_TIME_AFTER_LOCK", "medium",
                f"the document states {st[1]!r}, later than the real lock time {record['locked_at']}; fix the stated time or drop it.")
    return res


# ---------------------------------------------------------------------------
# verify

SIDECAR_LINE = re.compile(r"^([0-9a-f]{64})\s+\*?(.+?)\s*$")
HASHED_AT = re.compile(r"hashed\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z))")


def _resolve(rel: str, base: Path, extra_bases: list) -> Path | None:
    p = Path(rel)
    if p.is_absolute():
        return p
    for b in [base, *base.parents[:3], *extra_bases]:
        cand = b / rel
        if cand.exists():
            return cand
    return None


def read_sidecar(sidecar: str | Path, base_dirs: list | None = None) -> dict:
    sc = guard(Path(sidecar))
    files, lock_time, lock_source = [], None, None
    for line in sc.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            m = HASHED_AT.search(line)
            if m and lock_time is None:
                lock_time = dt.datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
                lock_source = f"'(hashed {m.group(1)})' comment in {sc.name}"
            continue
        m = SIDECAR_LINE.match(line)
        if m:
            files.append({"sha256": m.group(1), "as_written": m.group(2),
                          "path": _resolve(m.group(2), sc.parent, [Path(b) for b in base_dirs or []])})
    if lock_time is None:
        lock_time = _mtime(sc)
        lock_source = f"mtime of {sc.name} (proxy: copying or touching the file changes it)"
    return {"files": files, "locked_at": lock_time, "lock_source": lock_source}


def read_lock(lock_path: str | Path) -> dict:
    d = json.loads(guard(Path(lock_path)).read_text(encoding="utf-8"))
    return {
        "files": [{"sha256": e["sha256"], "as_written": e["path"], "path": Path(e["path"]), "role": e.get("role")} for e in d["files"]],
        "locked_at": dt.datetime.fromisoformat(d["locked_at"]),
        "lock_source": f"{BRAND} lock {Path(lock_path).name} (real clock at lock time)",
    }


def verify(prereg: str, lock_path: str | list | None = None, sidecar: str | list | None = None, results: list | None = None,
           locked_at: str | None = None, tolerance_min: float = 5.0, base_dirs: list | None = None,
           header_lines: int = 8) -> Result:
    """Verify a pre-registration against one lock or a chain of locks (an original plus amendments).

    In a chain, each file is checked against its latest pin; an earlier pin that a later lock replaced is
    reported as superseded (info). Results must be newer than the latest lock in the chain."""
    p = guard(Path(prereg))
    res = Result("prereg.verify", f"Pre-registration verify: {p.name}")
    as_list = lambda x: [] if x is None else ([x] if isinstance(x, (str, Path)) else list(x))  # noqa: E731
    recs = []
    for lp in as_list(lock_path):
        recs.append(dict(read_lock(lp), name=Path(lp).name))
    for sp in as_list(sidecar):
        recs.append(dict(read_sidecar(sp, base_dirs), name=Path(sp).name))
    if not recs:
        raise ValueError("give a lock file or a sha256 sidecar")
    recs.sort(key=lambda r: r["locked_at"])
    res.inputs["prereg"] = str(p)
    res.inputs["locks"] = ", ".join(f"{r['name']} ({r['locked_at'].isoformat(timespec='seconds')})" for r in recs)
    lock_t: dt.datetime = recs[-1]["locked_at"]
    lock_src = recs[-1]["lock_source"]
    if locked_at:
        lock_t = dt.datetime.fromisoformat(locked_at)
        lock_src = "given on the command line (--locked-at)"
    tol = dt.timedelta(minutes=tolerance_min)

    # 1. hashes: latest pin per file wins
    latest: dict = {}
    history: dict = {}
    order: list = []
    for r in recs:
        for e in r["files"]:
            key = str(Path(e["path"]).resolve()) if e["path"] is not None else "?" + e["as_written"]
            if key not in latest:
                order.append(key)
            history.setdefault(key, []).append((r["name"], e["sha256"]))
            latest[key] = dict(e, lock=r["name"])
    rows, changed = [], []
    prereg_lock_time = None
    for r in recs:
        if any(e["path"] is not None and Path(e["path"]).resolve() == p.resolve() for e in r["files"]):
            prereg_lock_time = r["locked_at"]
            break
    for key in order:
        e = latest[key]
        q = e["path"]
        hist = history[key]
        superseded = [h for h in hist[:-1] if h[1] != e["sha256"]]
        for name, sha in superseded:
            res.add("PREREG_PIN_SUPERSEDED", "info", f"{e['as_written']}: pinned as {sha[:12]} in {name}, re-pinned as {e['sha256'][:12]} in {e['lock']} (a documented amendment).")
        if q is None or not Path(q).exists():
            res.add("PREREG_PIN_MISSING", "high", f"{e['as_written']} is pinned by {e['lock']} but not found.", file=e["as_written"])
            rows.append([e["as_written"], e["lock"], e["sha256"][:12], "missing", ""])
            continue
        if is_sealed(q):
            rows.append([e["as_written"], e["lock"], e["sha256"][:12], "sealed: not opened", ""])
            res.add("PREREG_PIN_SEALED_SKIPPED", "info", f"{e['as_written']} matches the sealed final-set pattern and was not opened.")
            continue
        now = sha256_file(q)
        ok = now == e["sha256"]
        rows.append([e["as_written"], e["lock"], e["sha256"][:12], "unchanged" if ok else f"CHANGED (now {now[:12]})",
                     _mtime(Path(q)).isoformat(timespec="seconds")])
        if not ok:
            changed.append((Path(q).resolve(), e))
    if prereg_lock_time is None:
        res.add("PREREG_NOT_IN_LOCK", "high", f"{p.name} is not among the files the lock pins.")
        prereg_lock_time = recs[0]["locked_at"]
    res.table("Pinned files (checked against their latest pin)", ["file", "pinned in", "pinned sha256", "now", "mtime"], rows)

    # 2. results newer than the lock; edits after results
    skipped: list = []
    result_files = list(iter_files(results or [], skipped))
    early = [(f, _mtime(f)) for f in result_files if _mtime(f) < lock_t]
    first_result = min((_mtime(f) for f in result_files), default=None)
    if early:
        res.add("RESULTS_PREDATE_LOCK", "high",
                f"{len(early)} of {len(result_files)} results files are older than the lock ({lock_t.isoformat(timespec='seconds')}).",
                examples=[[str(f), t.isoformat(timespec="seconds")] for f, t in early[:10]])
    for q, e in changed:
        qm = _mtime(q)
        if first_result is not None and qm > first_result:
            res.add("PREREG_EDITED_AFTER_RESULTS", "high",
                    f"{e['as_written']} no longer matches its pin in {e['lock']}, and its last edit ({qm.isoformat(timespec='milliseconds')}) "
                    f"is after the first results file ({first_result.isoformat(timespec='milliseconds')}).", file=str(q),
                    edited=qm.isoformat(timespec="milliseconds"), first_result=first_result.isoformat(timespec="milliseconds"))
        else:
            res.add("PREREG_HASH_CHANGED", "high", f"{e['as_written']} no longer matches its pin in {e['lock']}.", file=str(q))
    pm = _mtime(p)
    if all(q != p.resolve() for q, _ in changed) and pm > lock_t + tol:
        res.add("PREREG_TOUCHED_AFTER_LOCK", "info", f"{p.name} has a later mtime than the lock but the same content.")

    # 3. stated time versus the lock that first pinned this document
    st = stated_time(p, header_lines, prereg_lock_time.tzinfo)
    if st:
        delta_min = (st[0] - prereg_lock_time).total_seconds() / 60
        res.metrics["stated_time"] = st[0].isoformat(timespec="seconds")
        res.metrics["stated_text"] = st[1]
        res.metrics["stated_minus_lock_min"] = round(delta_min, 1)
        if st[0] > prereg_lock_time + tol:
            res.add("PREREG_STATED_TIME_AFTER_LOCK", "medium",
                    f"the document says {st[1]!r}, {delta_min:.0f} min after it was locked ({prereg_lock_time.isoformat(timespec='seconds')}). "
                    "Times written inside documents are estimates; order events by lock records and logs, not by stated times.",
                    stated=st[0].isoformat(timespec="seconds"), locked=prereg_lock_time.isoformat(timespec="seconds"),
                    minutes=round(delta_min, 1))
    res.metrics.update({
        "locked_at": lock_t.isoformat(timespec="seconds"), "lock_source": lock_src,
        "prereg_locked_at": prereg_lock_time.isoformat(timespec="seconds"),
        "prereg_mtime": pm.isoformat(timespec="seconds"),
        "n_locks": len(recs), "n_pinned": len(order), "n_changed": len(changed),
        "n_results_files": len(result_files), "n_results_older_than_lock": len(early),
        "first_result_mtime": first_result.isoformat(timespec="seconds") if first_result else None,
        "sealed_results_skipped": len(skipped),
    })
    if any("mtime" in r["lock_source"] for r in recs) and not locked_at:
        res.notes.append("At least one lock time is a file mtime. mtimes survive normal editing but not copying, syncing or touching, so treat them as a weak record.")
    if result_files:
        res.notes.append("Results ordering uses file mtimes; downloaded results carry download times, which can only make them look later, not earlier.")
    return res
