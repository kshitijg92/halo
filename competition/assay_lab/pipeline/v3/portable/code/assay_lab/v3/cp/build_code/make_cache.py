"""Cache one split's acquisitions as float32 feature matrices + metadata (data/cache_<split>.pkl) and record source sha256s.
Feature selection (per feature group, computed ONLY from that split's plates): CellProfiler features that are not metadata / location /
neighbour / count features, present on every plate of the group, with finite non-zero DMSO MAD and >= 12 non-missing DMSO values on every plate.
Compound subsets are restricted to the split's compound partition (data/compound_partition.json; JUMP-MOA 50 eval / 40 train;
CPJUMP1 / Target-2 156 eval / 104 train by BRD core ID): train -> train compounds; dev and final -> eval compounds.
Usage: python -I make_cache.py <train|dev|final>"""
import hashlib, json, pickle, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import registry, CIM

CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]
SP = re.compile(r"_Location_|_Neighbors_|Center_[XYZ]|BoundingBox|Object_Number|_Count$|Children_.*_Count")
META = ["Metadata_Plate", "Metadata_Well", "Metadata_broad_sample", "Metadata_pert_type", "Metadata_control_type"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PART = Path(__file__).resolve().parents[4] / "assay_lab/cellpainting/data/compound_partition.json"  # PORTABLE (path); V3 W3 patch: read-only
BANNED_CORES = {"BRD-K32730239"}  # V3 W3 patch


def assemble(split, R, side, verbose=True):
    """V3 W3 refactor of main(): same feature selection and compound restriction, returns the cache dict in memory.
    side = 'train' | 'eval' (compound partition). Held-out profile files may carry a re-imaging suffix in Metadata_Plate
    (Bleaching batch: BR00116991A); s['profile_barcode'] names it, s['barcode'] is the physical plate."""
    part = json.loads(PART.read_text())
    allowed_moa = set(part[f"moa_{side}"]); allowed_core = set(part[f"cmp_{side}_core"]) - BANNED_CORES
    pmap = None
    frames, prov = {}, {}
    for s in R:
        f = pd.read_csv(s["path"])
        f["Metadata_control_type"] = f["Metadata_control_type"].fillna("")
        assert set(f.Metadata_Plate.astype(str)) == {s.get("profile_barcode", s["barcode"])}, s["key"]
        if s["layout"] == "JUMP-MOA":
            if pmap is None:
                pm = pd.read_csv(CIM / "compound_platemap.tsv", sep="\t"); pmap = dict(zip(pm.well_position, pm.broad_sample.fillna("DMSO")))
            assert (f.Metadata_Well.map(pmap) == f.Metadata_broad_sample.fillna("DMSO")).mean() == 1.0, s["key"]
            keep = f.Metadata_broad_sample.isin(allowed_moa)
        elif s["pert"] == "orf":
            keep = pd.Series(True, index=f.index)  # ORF plates (dev only; one-physical-plate members); no train ORF exists
        else:
            keep = f.Metadata_broad_sample.fillna("").str[:13].isin(allowed_core)
        # treatment wells outside the split's compound partition are relabelled 'excluded' (never analysed); DMSO wells kept
        f.loc[f.Metadata_pert_type.eq("trt") & ~keep, "Metadata_pert_type"] = "excluded"
        frames[s["key"]] = (f, s); prov[s["path"]] = sha(s["path"])
        if verbose:
            print(s["key"], len(f), "trt kept", int(f.Metadata_pert_type.eq("trt").sum()), "negcon", int(f.Metadata_control_type.eq("negcon").sum()), flush=True)
    groups = sorted({s["group"] for s in R})
    out = {"split": split, "features": {}, "plates": {}}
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
        if verbose:
            print(g, len(feats), "features", len(keys), "acquisitions", flush=True)
    return out, prov


def main(split):
    raise RuntimeError("V3 W3: caches are assembled in memory by v3/cp/gen.py (assemble); train uses the frozen cache_train.pkl read-only")


if __name__ == "__main__":
    main(sys.argv[1])
