"""Load evaluation runs (per-case scores and trajectories) from common layouts.

A run is either
- a JSONL file with one row per case, or
- a directory of JSON files, one per case (files starting with ``_`` are run metadata and skipped).

Field names are dotted paths, so the same loader reads ``{"strict": true}`` rows
and ``{"score": {"strict": 1}}`` records. Cases can be grouped into scoring
units (for example the two members of a matched pair) with ``unit_regex``: the
regex is deleted from the case id to give the unit id, and ``unit_agg``
combines member scores (``all``: the unit passes only if every member passes).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io import get_path, guard, read_json, read_jsonl


@dataclass
class RunOptions:
    id_field: str = "case_id"
    score_field: str = "strict"
    traj_field: str | None = None
    traj_subfield: str | None = None
    unit_regex: str | None = None
    unit_agg: str = "all"  # all | mean | sum


@dataclass
class Run:
    label: str
    source: str
    members: dict = field(default_factory=dict)  # case id -> {"score": float, "traj": str | None}
    units: dict = field(default_factory=dict)  # unit id -> score
    aggregate_only: bool = False
    n_declared: int | None = None

    @property
    def total(self) -> float:
        return float(sum(self.units.values()))

    @property
    def n(self) -> int:
        return self.n_declared if self.aggregate_only else len(self.units)


def _score(v: Any) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    raise ValueError(f"score is not numeric: {v!r}")


def _traj(row: dict, opts: RunOptions) -> str | None:
    if not opts.traj_field:
        return None
    v = get_path(row, opts.traj_field, None)
    if v is None:
        return None
    if opts.traj_subfield and isinstance(v, list):
        v = [get_path(t, opts.traj_subfield, None) for t in v]
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def unit_of(case_id: str, unit_regex: str | None) -> str:
    return re.sub(unit_regex, "", case_id) if unit_regex else case_id


def _aggregate(scores: list, how: str) -> float:
    if how == "all":
        return 1.0 if all(s >= 1.0 for s in scores) else 0.0
    if how == "mean":
        return sum(scores) / len(scores)
    if how == "sum":
        return float(sum(scores))
    raise ValueError(f"unknown unit_agg {how!r}")


def rows_of(path: str | Path) -> list:
    p = guard(path)
    if p.is_dir():
        rows = []
        for f in sorted(p.iterdir()):
            if f.suffix == ".json" and not f.name.startswith("_"):
                rows.append(read_json(f))
        if not rows:
            raise ValueError(f"{p}: no per-case JSON files")
        return rows
    return read_jsonl(p)


def load_run(path: str | Path, opts: RunOptions | None = None, label: str | None = None) -> Run:
    opts = opts or RunOptions()
    run = Run(label=label or Path(path).name, source=str(path))
    for row in rows_of(path):
        cid = str(get_path(row, opts.id_field))
        if cid in run.members:
            raise ValueError(f"{path}: duplicate case id {cid}")
        run.members[cid] = {"score": _score(get_path(row, opts.score_field)), "traj": _traj(row, opts)}
    groups: dict = {}
    for cid, m in run.members.items():
        groups.setdefault(unit_of(cid, opts.unit_regex), []).append(m["score"])
    run.units = {u: _aggregate(s, opts.unit_agg) for u, s in sorted(groups.items())}
    return run


AGG_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+)\s*$")


def is_aggregate(spec: str) -> bool:
    return bool(AGG_RE.match(spec))


def aggregate_run(spec: str, label: str) -> Run:
    """A run known only by its total, written ``k/n``. When k == n every case passed, which is exact per case."""
    m = AGG_RE.match(spec)
    if not m:
        raise ValueError(f"not an aggregate k/n: {spec!r}")
    k, n = float(m.group(1)), int(m.group(2))
    run = Run(label=label, source=f"aggregate {spec}", aggregate_only=True, n_declared=n)
    run.units = {"__total__": k}
    return run


def load_spec(spec: str, opts: RunOptions, label: str) -> Run:
    return aggregate_run(spec, label) if is_aggregate(spec) else load_run(spec, opts, label)


def parse_named(spec: str) -> tuple:
    """``NAME=a,b,c`` -> (NAME, [a, b, c])."""
    if "=" not in spec:
        raise ValueError(f"expected NAME=VALUE[,VALUE...], got {spec!r}")
    name, rest = spec.split("=", 1)
    return name.strip(), [s for s in rest.split(",") if s]


def load_cluster_map(path: str, key_field: str, cluster_field: str, unit_regex: str | None) -> dict:
    """Map unit id -> cluster from a JSONL file (for example a hidden-label file with a template id)."""
    out: dict = {}
    for row in read_jsonl(path):
        u = unit_of(str(get_path(row, key_field)), unit_regex)
        c = str(get_path(row, cluster_field))
        if out.setdefault(u, c) != c:
            raise ValueError(f"unit {u} maps to two clusters ({out[u]}, {c})")
    return out
