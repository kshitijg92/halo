"""Optional upstream stage: build the CP train cache from the raw CellProfiler profiles (rebuild.sh --upstream-cache DIR).

Same computation as assay_lab/cellpainting/code/make_cache.py main("train") (the code that wrote cache_train.pkl, sha256 28e5c879...;
the V3 copy cp/build_code/make_cache.py keeps it as assemble()): for each of the 15 train acquisitions of sources.registry()["train"]
read the profile CSV, relabel treatment wells outside the train compound partition as 'excluded', keep CellProfiler features present on
every plate of the group with finite non-zero DMSO MAD and >= 12 DMSO values, and store float32 X + 5 metadata columns per plate.
Differences: paths are rebased onto --raw (fetch_inputs.sh --upstream-raw); the result is written with cache_io.save (npz + json, no
pickle); the source sha256s are checked against tools/upstream_cp_raw.tsv instead of written to source_sha256_train.json.

Usage: python -I -B make_cache_train.py --raw DIR --out-stem STEM [--compare-stem STEM] [--compare-pickle PKL]
  --compare-stem    require <STEM>.json and <STEM>.npz to equal the new files byte for byte (the bundled cache)
  --compare-pickle  also require the new cache to equal the original pickle object for object (author check; loads a pickle)
Last line of output: OK ... or FAIL ...; exit 0 / 1."""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BC = HERE.parent / "code/assay_lab/v3/cp/build_code"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _mod("v3_cp_sources", BC / "sources.py")
CIO = _mod("v3_cp_cache_io", BC / "cache_io.py")
SP = re.compile(r"_Location_|_Neighbors_|Center_[XYZ]|BoundingBox|Object_Number|_Count$|Children_.*_Count")
META = ["Metadata_Plate", "Metadata_Well", "Metadata_broad_sample", "Metadata_pert_type", "Metadata_control_type"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(raw: Path, part_path: Path):
    want = {}
    for ln in (HERE / "upstream_cp_raw.tsv").read_text().splitlines():
        if ln and not ln.startswith("#"):
            rel, h, _url = ln.split("\t")
            want[rel] = h
    root = Path(S.__file__).resolve().parents[4]
    R = [dict(s, path=str(raw / Path(s["path"]).relative_to(root))) for s in S.registry()["train"]]
    cim = raw / Path(S.CIM).relative_to(root)
    # --- from here: make_cache.py main("train"), unchanged apart from the paths and the sha256 check ---
    part = json.loads(part_path.read_text())
    side = "train"
    allowed_moa = set(part[f"moa_{side}"]); allowed_core = set(part[f"cmp_{side}_core"])
    pm = pd.read_csv(cim / "compound_platemap.tsv", sep="\t"); pmap = dict(zip(pm.well_position, pm.broad_sample.fillna("DMSO")))
    frames, prov = {}, {}
    for s in R:
        f = pd.read_csv(s["path"])
        f["Metadata_control_type"] = f["Metadata_control_type"].fillna("")
        assert set(f.Metadata_Plate.astype(str)) == {s["barcode"]}, s["key"]
        if s["layout"] == "JUMP-MOA":
            assert (f.Metadata_Well.map(pmap) == f.Metadata_broad_sample.fillna("DMSO")).mean() == 1.0, s["key"]
            keep = f.Metadata_broad_sample.isin(allowed_moa)
        elif s["pert"] == "orf":
            keep = pd.Series(True, index=f.index)
        else:
            keep = f.Metadata_broad_sample.fillna("").str[:13].isin(allowed_core)
        f.loc[f.Metadata_pert_type.eq("trt") & ~keep, "Metadata_pert_type"] = "excluded"
        frames[s["key"]] = (f, s); prov[s["path"]] = sha(s["path"])
        print(s["key"], len(f), "trt kept", int(f.Metadata_pert_type.eq("trt").sum()), "negcon", int(f.Metadata_control_type.eq("negcon").sum()), flush=True)
    groups = sorted({s["group"] for s in R})
    out = {"split": "train", "features": {}, "plates": {}}
    for g in groups:
        keys = [s["key"] for s in R if s["group"] == g]
        f0 = frames[keys[0]][0]
        feats = [c for c in f0.columns if not c.startswith("Metadata_") and not SP.search(c)]
        ok = np.ones(len(feats), bool)
        for k in keys:
            f = frames[k][0]
            ok &= np.array([c in f.columns for c in feats])
            c = f.loc[f.Metadata_control_type.eq("negcon"), [x for x in feats if x in f.columns]].reindex(columns=feats)
            s_ = c.sub(c.median()).abs().median() * 1.4826
            ok &= ((s_ > 1e-9) & np.isfinite(s_) & (c.notna().sum() >= 12)).to_numpy()
        feats = [x for x, o in zip(feats, ok) if o]
        out["features"][g] = feats
        for k in keys:
            f, s = frames[k]
            m = f[META].copy().reset_index(drop=True)
            out["plates"][k] = {"meta": m, "X": f[feats].to_numpy(np.float32), "info": {kk: v for kk, v in s.items() if kk != "path"}}
        print(g, len(feats), "features", len(keys), "acquisitions", flush=True)
    # --- end of make_cache.py logic ---
    bad = [p for p in prov if want.get(str(Path(p).relative_to(raw))) != prov[p]]
    assert not bad and len(prov) == 15, f"raw profiles differ from tools/upstream_cp_raw.tsv: {bad}"
    assert sha(cim / "compound_platemap.tsv") == want[str((cim / "compound_platemap.tsv").relative_to(raw))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out-stem", required=True)
    ap.add_argument("--partition", default="assay_lab/cellpainting/data/compound_partition.json",
                    help="compound_partition.json (default: relative to the cwd = the rebuild root)")
    ap.add_argument("--compare-stem")
    ap.add_argument("--compare-pickle")
    a = ap.parse_args()
    Path(a.out_stem).parent.mkdir(parents=True, exist_ok=True)
    cache = build(Path(a.raw).resolve(), Path(a.partition))
    CIO.save(cache, a.out_stem)
    res = {"json_sha256": sha(a.out_stem + ".json"), "npz_sha256": sha(a.out_stem + ".npz"), "digest": CIO.digest(CIO.load(a.out_stem))}
    ok = True
    if a.compare_stem:
        res["bundled_json_sha256"], res["bundled_npz_sha256"] = sha(a.compare_stem + ".json"), sha(a.compare_stem + ".npz")
        res["bytes_identical_to_bundle"] = res["json_sha256"] == res["bundled_json_sha256"] and res["npz_sha256"] == res["bundled_npz_sha256"]
        ok &= res["bytes_identical_to_bundle"]
    if a.compare_pickle:
        import pickle
        with open(a.compare_pickle, "rb") as f:
            orig = pickle.load(f)
        res["differences_vs_pickle"] = CIO.compare(orig, cache)
        res["digest_pickle"] = CIO.digest(orig)
        ok &= not res["differences_vs_pickle"] and res["digest_pickle"] == CIO.digest(cache)
    print(json.dumps(res))
    print(("OK" if ok else "FAIL") + " upstream cache " + json.dumps({k: v for k, v in res.items() if "identical" in k or k == "digest"}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
