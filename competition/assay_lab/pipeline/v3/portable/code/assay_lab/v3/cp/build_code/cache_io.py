"""PORTABLE (not in the pinned V3 tree): pickle-free storage for the CP train cache.

The original cache (assay_lab/cellpainting/data/cache_train.pkl, written by assay_lab/cellpainting/code/make_cache.py) is a dict
  {"split": str, "features": {group: [feature names]}, "plates": {key: {"meta": DataFrame, "X": float32 array, "info": dict}}}.
Here it is stored as two files with no pickle anywhere:
  <stem>.json  split, features, plate order, info dicts, meta columns (strings; JSON null = the float NaN of a missing
               Metadata_broad_sample), and per plate the X array's name, dtype, shape and memory order;
  <stem>.npz   one .npy member per plate ("X_00", "X_01", ...), written with fixed zip timestamps so the same content gives the
               same bytes; loaded with allow_pickle=False.
load() rebuilds the same objects: insertion order of every dict, meta as one object block with a RangeIndex, NaN as a Python
float, X float32 in its original (Fortran) memory order. digest() is a content hash that does not depend on the container bytes.
Stdlib + numpy + pandas only.
"""
import hashlib
import io
import json
import math
import zipfile

import numpy as np
import pandas as pd

FORMAT = "v3-cp-cache-npz-1"
META_COLS = ["Metadata_Plate", "Metadata_Well", "Metadata_broad_sample", "Metadata_pert_type", "Metadata_control_type"]
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def _cell(x):
    if isinstance(x, str):
        return x
    if isinstance(x, float) and math.isnan(x):
        return None
    raise TypeError(f"unsupported meta cell type {type(x).__name__}")


def save(cache: dict, stem) -> None:
    """Write <stem>.json and <stem>.npz."""
    stem = str(stem)
    doc = {"format": FORMAT, "split": cache["split"], "features": cache["features"], "plates": []}
    arrays = []
    for i, (key, pl) in enumerate(cache["plates"].items()):
        m, X = pl["meta"], pl["X"]
        assert list(m.columns) == META_COLS, key
        assert isinstance(m.index, pd.RangeIndex) and m.index.start == 0 and m.index.step == 1, key
        assert all(str(t) == "object" for t in m.dtypes), key
        order = "F" if X.flags["F_CONTIGUOUS"] and not X.flags["C_CONTIGUOUS"] else "C"
        name = f"X_{i:02d}"
        doc["plates"].append({"key": key, "info": pl["info"], "n_wells": len(m),
                              "meta": {c: [_cell(x) for x in m[c].tolist()] for c in META_COLS},
                              "X": {"name": name, "dtype": str(X.dtype), "shape": list(X.shape), "order": order}})
        arrays.append((name, np.asfortranarray(X) if order == "F" else np.ascontiguousarray(X)))
    with open(stem + ".json", "w") as f:
        json.dump(doc, f, ensure_ascii=True, allow_nan=False)
        f.write("\n")
    with zipfile.ZipFile(stem + ".npz", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, arr in arrays:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def load(stem) -> dict:
    """Rebuild the cache dict from <stem>.json + <stem>.npz (no pickle)."""
    stem = str(stem)
    with open(stem + ".json") as f:
        doc = json.load(f)
    assert doc["format"] == FORMAT, doc.get("format")
    out = {"split": doc["split"], "features": doc["features"], "plates": {}}
    with np.load(stem + ".npz", allow_pickle=False) as z:
        for p in doc["plates"]:
            n = p["n_wells"]
            arr = np.empty((n, len(META_COLS)), dtype=object)
            for j, c in enumerate(META_COLS):
                vals = p["meta"][c]
                assert len(vals) == n, (p["key"], c)
                arr[:, j] = [float("nan") if v is None else v for v in vals]
            meta = pd.DataFrame(arr, columns=META_COLS)
            X = z[p["X"]["name"]]
            assert str(X.dtype) == p["X"]["dtype"] and list(X.shape) == p["X"]["shape"], p["key"]
            want_f = p["X"]["order"] == "F"
            assert bool(X.flags["F_CONTIGUOUS"] and not X.flags["C_CONTIGUOUS"]) == want_f or X.ndim < 2 or min(X.shape) <= 1, p["key"]
            out["plates"][p["key"]] = {"meta": meta, "X": X, "info": p["info"]}
    return out


def digest(cache: dict) -> str:
    """Content sha256 of a cache dict (split, features, plate order, info, meta cells with their Python types, X dtype/shape/order/bytes)."""
    h = hashlib.sha256()

    def up(s):
        h.update(s.encode() + b"\x00")
    up(cache["split"])
    up(json.dumps(cache["features"]))
    for key, pl in cache["plates"].items():
        up(key)
        up(json.dumps(pl["info"]))
        m = pl["meta"]
        up(json.dumps([list(m.columns), type(m.index).__name__, m.index.start, m.index.stop, m.index.step, [str(t) for t in m.dtypes]]))
        for c in m.columns:
            up(json.dumps([[type(x).__name__, None if isinstance(x, float) and math.isnan(x) else x] for x in m[c].tolist()]))
        X = pl["X"]
        up(json.dumps([str(X.dtype), list(X.shape), bool(X.flags["F_CONTIGUOUS"]), bool(X.flags["C_CONTIGUOUS"])]))
        h.update(np.ascontiguousarray(X).tobytes())
    return h.hexdigest()


def compare(a: dict, b: dict) -> list:
    """Differences between two cache dicts ([] = identical objects for every use the builders make)."""
    bad = []
    if a["split"] != b["split"]:
        bad.append("split")
    if list(a["features"]) != list(b["features"]) or any(a["features"][g] != b["features"][g] for g in a["features"]):
        bad.append("features")
    if list(a["plates"]) != list(b["plates"]):
        bad.append("plate keys/order")
        return bad
    for k in a["plates"]:
        pa, pb = a["plates"][k], b["plates"][k]
        if list(pa) != list(pb):
            bad.append(f"{k}: plate dict keys")
        if pa["info"] != pb["info"] or list(pa["info"]) != list(pb["info"]) or \
                any(type(pa["info"][x]) is not type(pb["info"][x]) for x in pa["info"]):
            bad.append(f"{k}: info")
        ma, mb = pa["meta"], pb["meta"]
        if list(ma.columns) != list(mb.columns) or not ma.index.equals(mb.index) or type(ma.index) is not type(mb.index) \
                or list(map(str, ma.dtypes)) != list(map(str, mb.dtypes)) or not ma.equals(mb):
            bad.append(f"{k}: meta frame")
        for c in ma.columns:
            ta = [type(x).__name__ for x in ma[c].tolist()]
            tb = [type(x).__name__ for x in mb[c].tolist()]
            if ta != tb:
                bad.append(f"{k}: meta {c} cell types")
        Xa, Xb = pa["X"], pb["X"]
        if Xa.dtype != Xb.dtype or Xa.shape != Xb.shape or Xa.flags["F_CONTIGUOUS"] != Xb.flags["F_CONTIGUOUS"] \
                or Xa.flags["C_CONTIGUOUS"] != Xb.flags["C_CONTIGUOUS"]:
            bad.append(f"{k}: X dtype/shape/order")
        elif not np.array_equal(Xa, Xb, equal_nan=True) or np.ascontiguousarray(Xa).tobytes() != np.ascontiguousarray(Xb).tobytes():
            bad.append(f"{k}: X values")
    return bad
