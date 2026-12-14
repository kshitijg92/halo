"""One-time conversion of the CP train cache from pickle to npz + json (run by the portable-copy author; judges never need it).

Usage: python -I -B convert_cache.py --pkl assay_lab/cellpainting/data/cache_train.pkl --out-stem <dir>/cache_train
Loads the pickle (the project's own file), writes <stem>.json + <stem>.npz with cache_io.save, reloads them with cache_io.load (no
pickle), and requires cache_io.compare(pickle, reloaded) == []. Prints both content digests and the file sha256s as JSON."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/assay_lab/v3/cp/build_code"))
import cache_io  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out-stem", required=True)
    a = ap.parse_args()
    with open(a.pkl, "rb") as f:
        orig = pickle.load(f)
    cache_io.save(orig, a.out_stem)
    back = cache_io.load(a.out_stem)
    diff = cache_io.compare(orig, back)
    res = {"pkl": a.pkl, "pkl_sha256": sha(a.pkl), "json_sha256": sha(a.out_stem + ".json"), "npz_sha256": sha(a.out_stem + ".npz"),
           "digest_pickle": cache_io.digest(orig), "digest_npz": cache_io.digest(back), "differences": diff}
    print(json.dumps(res, indent=1))
    if diff or res["digest_pickle"] != res["digest_npz"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
