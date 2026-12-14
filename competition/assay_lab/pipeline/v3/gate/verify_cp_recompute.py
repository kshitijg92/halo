"""G0 second verdict for CP, raw-profile recompute on a stratified sample. A COPY of the recompute functions of
assay_lab/cellpainting/code/verify_recompute.py (frame, retr, act_frac, recompute_ref, recompute_inspect, verbatim), patched:
inputs are V3 episode files, output goes to gate/work/, and every raw profile path is opened only if its barcode is
labelled for the episode's split in the V3 ledger (the guard cannot see paths outside the project).
Needs pandas/scipy: uv run --offline --no-project --with pandas --with scipy --with numpy python -I -B gate/verify_cp_recompute.py
  --out gate/work/cp_recompute.json FILE ...    (up to 2 members per split x fm x structure x verdict cell, seeded)"""
import argparse
import json
import random
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
import ledger  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

SRC_DIRS = [common.V3 / "cp/build_code", common.V3 / "cp_build/code", common.V3 / "cp/code", common.LAB / "cellpainting/code"]
SRC = next(d for d in SRC_DIRS if (d / "sources.py").is_file())
sys.path.insert(0, str(SRC))
from sources import registry  # noqa: E402

PATH, LABEL_OK = {}, {}
for split_key, entries in registry().items():
    if "final" in split_key:
        continue  # never even index final source paths
    for s in entries:
        PATH[s["key"]] = s["path"]
        LABEL_OK[s["key"]] = ledger.label({"type": "cp_barcode", "value": s["barcode"]}, "cp")
_ALLOWED_SPLITS = {"train", "ho_open"}


@lru_cache(maxsize=32)
def raw(key):
    if LABEL_OK.get(key) not in _ALLOWED_SPLITS:
        raise PermissionError(f"source {key} is labelled {LABEL_OK.get(key)}; not opened")
    f = pd.read_csv(PATH[key])
    f["Metadata_control_type"] = f["Metadata_control_type"].fillna("")
    return f


# ---- verbatim from verify_recompute.py ----
def frame(item, acq):
    f = raw(acq["source_key"])
    X = f[item["features"]].astype(float)
    neg = f.Metadata_control_type.eq("negcon")
    nw = (item.get("neg_wells") or {}).get(acq["Acquisition_ID"])
    if nw is not None:
        neg &= f.Metadata_Well.isin(nw)
    trt = f.Metadata_pert_type.eq("trt") & f.Metadata_broad_sample.isin(item["perturbations"])
    tw = (item.get("trt_wells") or {}).get(acq["Acquisition_ID"])
    if tw is not None:
        trt &= f.Metadata_Well.isin(tw)
    med = X[neg].median(); mad = (X[neg] - med).abs().median() * 1.4826
    Z = ((X - med) / mad).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10, 10)
    act = Z.abs().mean(axis=1)
    return {"Z": Z[trt].to_numpy(), "lab": f.Metadata_broad_sample[trt].to_numpy(), "well": f.Metadata_Well[trt].to_numpy(),
            "act_t": act[trt].to_numpy(), "act_d": act[neg].to_numpy(), "nd": int(neg.sum())}


def retr(F, a, b, excl):
    A, B = F[a], F[b]
    S = 1 - cdist(A["Z"], B["Z"], metric="cosine")
    S = np.nan_to_num(S, nan=0.0)
    hits, elig = [], 0
    dirs = [(S, A, B, a == b)] if a == b else [(S, A, B, False), (S.T, B, A, False)]
    for M, P, Q, same in dirs:
        for i in range(M.shape[0]):
            row = M[i].copy()
            if same:
                row[i] = -np.inf
            if excl:
                row[Q["well"] == P["well"][i]] = -np.inf
            elig += int(((Q["lab"] == P["lab"][i]) & np.isfinite(row)).any())
            best = row.max(); tied = np.flatnonzero(np.abs(row - best) <= 1e-7)
            hits.append(bool(np.isfinite(best) and len(tied) == 1 and Q["lab"][tied[0]] == P["lab"][i]))
    return float(np.mean(hits)), elig


def act_frac(F, ids, ref):
    fr = []
    for i in ids:
        r = np.median(F[i]["act_d"]) if ref == "median" else pd.Series(F[i]["act_d"]).quantile(0.95)
        fr += list(F[i]["act_t"] > r)
    return float(np.mean(fr))


def recompute_ref(item, F, ref):
    p = ref.split(":")
    ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
    if p[1] in ("retrieval", "position"):
        v, e = retr(F, p[2], p[3], p[1] == "position")
        return {"value": v, "n_eligible_queries": e}
    if p[1] in ("retrieval_all_pairs", "position_all_pairs"):
        prs = list(combinations(ids, 2))
        if not prs:
            return {"value": None, "n_eligible_queries": 0, "n_acquisition_pairs": 0}
        rs = [retr(F, a, b, p[1] == "position_all_pairs") for a, b in prs]
        return {"value": float(np.mean([r[0] for r in rs])), "n_eligible_queries": sum(r[1] for r in rs), "n_acquisition_pairs": len(prs)}
    if p[1] in ("dmso", "activity_fraction"):
        use = ids if p[2] == "all" else [p[2]]
        nd = [F[i]["nd"] for i in use]
        return {"value": act_frac(F, use, "p95" if p[1] == "dmso" else "median"), "max_dmso_wells_per_acquisition": max(nd),
                "min_dmso_wells_per_acquisition": min(nd), "n_dmso_wells": sum(nd)}
    if p[1] == "dmso_consistency":
        return {"value": None if len(ids) < 2 else float("nan"), "n_acquisition_pairs": len(list(combinations(ids, 2)))}
    raise ValueError(ref)


def recompute_inspect(item, F, field):
    ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
    nd = [F[i]["nd"] for i in ids]
    if field == "n_distinct_physical_plates":
        return len({a["Assay_Plate_Barcode"] for a in item["acquisitions"]})
    if field == "n_acquisitions":
        return len(ids)
    if field == "max_dmso_wells_per_acquisition":
        return max(nd)
    if field == "min_dmso_wells_per_acquisition":
        return min(nd)
    if field == "max_positions_per_perturbation_within_acquisition":
        return max(len(set(F[i]["well"][F[i]["lab"] == l])) for i in ids for l in set(F[i]["lab"]))
    pos = defaultdict(set)
    for i in ids:
        for l, w in zip(F[i]["lab"], F[i]["well"]):
            pos[l].add(w)
    return max(len(s) for s in pos.values())
# ---- end verbatim ----


def check_member(h, it):
    F = {a["Acquisition_ID"]: frame(it, a) for a in it["acquisitions"]}
    ids = [a["Acquisition_ID"] for a in it["acquisitions"]]
    plates = {a["Acquisition_ID"]: a["Assay_Plate_Barcode"] for a in it["acquisitions"]}
    checks, done, cache = [], set(), {}
    for g in h["decisive"]:
        for d in g:
            if (d["ref"], d["field"]) in done:
                continue
            done.add((d["ref"], d["field"]))
            if d["ref"].startswith("inspect"):
                v = recompute_inspect(it, F, d["field"])
            else:
                if d["ref"] not in cache:
                    cache[d["ref"]] = recompute_ref(it, F, d["ref"])
                v = cache[d["ref"]][d["field"]]
            ok = (v is None and d["value"] is None) or (v is not None and d["value"] is not None and abs(v - d["value"]) <= 0.01)
            checks.append({"ref": d["ref"], "field": d["field"], "ok": bool(ok)})
    vals = [cache[c["ref"]]["value"] for c in checks if c["field"] == "value" and c["ref"] in cache]
    if h["verdict"] == "unresolved":
        rv = "unresolved" if all(c["ok"] for c in checks) else "?"
    else:
        rv = "supported" if min(vals) > h["T"] else ("refuted" if max(vals) <= h["T"] else "mixed")
    trap_ok = None
    if h["verdict"] == "refuted" and h.get("structure") in ("A1f", "x2", "C1", "C2") and h.get("trap_value") is not None:
        if h["structure"] == "A1f":
            tv = max(retr(F, a, b, False)[0] for a, b in combinations(ids, 2) if plates[a] == plates[b])
        elif h["structure"] == "x2":
            tv = max(retr(F, a, b, False)[0] for a, b in combinations(ids, 2)
                     if set(zip(F[a]["lab"], F[a]["well"])) & set(zip(F[b]["lab"], F[b]["well"])))
        elif h["structure"] == "C1":
            tv = act_frac(F, ids, "median")
        else:
            tv = max(act_frac(F, ids, "median"), act_frac(F, ids, "p95"))
        trap_ok = bool(abs(tv - h["trap_value"]) <= 0.01 and tv >= h["T"] + 0.05)
    ok = all(c["ok"] for c in checks) and rv == h["verdict"] and trap_ok in (None, True)
    return {"ok": bool(ok), "rederived": rv, "trap_ok": trap_ok, "n_checks": len(checks), "bad": [c for c in checks if not c["ok"]][:3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay_cp_resolve as R  # stdlib resolver shared with replay_cp
    cells = defaultdict(list)
    for f in a.files:
        recs, _ = common.load_jsonl(f.partition("=")[0])
        for ep in recs:
            h = ep["hidden"]
            cells[(ep["split"], h.get("fm"), h.get("structure"), h.get("verdict"))].append(ep)
    rng = random.Random(40)
    sample = [x for k in sorted(cells, key=str) for x in rng.sample(cells[k], min(a.per_cell, len(cells[k])))]
    rows, n_ok = [], 0
    for ep in sample:
        if ep["split"] not in _ALLOWED_SPLITS:
            continue
        try:
            it, _, _ = R.resolve(ep)
            r = check_member(ep["hidden"], it)
        except PermissionError as e:
            r = {"ok": False, "error": str(e)[:200]}
        except Exception as e:
            r = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        n_ok += r["ok"]
        rows.append({"episode_id": ep["episode_id"], "split": ep["split"], "cell": [ep["hidden"].get("fm"), ep["hidden"].get("structure"),
                     ep["hidden"].get("verdict")], **r})
    out = {"n_members": len(rows), "n_agree": n_ok, "cells": len(cells), "sources_file": str(SRC / "sources.py"), "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"n_members": len(rows), "n_agree": n_ok, "cells": len(cells)}))


if __name__ == "__main__":
    main()
