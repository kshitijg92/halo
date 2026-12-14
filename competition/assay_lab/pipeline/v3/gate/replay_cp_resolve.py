"""Resolve a CP episode's engine item and precomputed output table (stdlib only; shared by replay_cp.py and verify_cp_recompute.py).
Search order: <episode file dir>/data, v3/cp/work/data (W3), v3/cp_build/data, v3/cp/data, assay_lab/cellpainting/data (frozen; final files are guard-denied).
Files: items_<case_id prefix>.jsonl and outputs_<case_id prefix>.json, as the frozen env reads them."""
import json
from functools import lru_cache
from pathlib import Path

import common

DATA_DIRS = [common.V3 / "cp/work/data", common.V3 / "cp_build/data", common.V3 / "cp/data", common.LAB / "cellpainting/data"]


def _data_dirs(ep):
    d = [Path(ep["_file"]).parent / "data"] if ep.get("_file") else []
    return d + DATA_DIRS


@lru_cache(maxsize=16)
def _items(path):
    return {r["item_id"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}


@lru_cache(maxsize=16)
def _outputs(path):
    return json.loads(Path(path).read_text())


def resolve(ep):
    """-> (item, outputs of that item, data dir)."""
    pub = ep["public"]
    item_id = pub.get("item_id", pub["case_id"])
    prefix = pub["case_id"].split("_")[0]
    for d in _data_dirs(ep):
        ip, op = d / f"items_{prefix}.jsonl", d / f"outputs_{prefix}.json"
        if ip.is_file() and op.is_file():
            items = _items(str(ip))
            if item_id in items:
                return items[item_id], _outputs(str(op))[item_id], str(d)
    raise FileNotFoundError(f"no items_/outputs_{prefix} holding {item_id}")
