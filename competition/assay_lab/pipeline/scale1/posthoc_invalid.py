"""SCALE-1 POST-HOC sensitivity (not pre-registered; written Dec 8 after SCORE_SCALE.json). Question: how much of r3_extract's
lead comes from the base model's invalid replies, which the pre-registered rule counts as wrong?

Per subset (main, broad, all): drop every claim where either arm of the pair is invalid, then recompute out_of_scope F1 for both
arms and the paired paper-clustered bootstrap difference (B 10,000, seed 20261208), with score_run1's metrics unchanged.
Also counts base invalids by finish reason. Writes POSTHOC_INVALID.json.  Usage: posthoc_invalid.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_scale as SS  # noqa: E402

S = SS.S
B = 10000
PAIRS = [("r3_extract", "base_on_extract"), ("r3_extract", "base_on_direct"), ("r3_direct", "base_on_direct")]
VALID = ("in_scope", "out_of_scope")


def paired(pa, pb, ref, ids, paper):
    byp = defaultdict(list)
    for e in ids:
        byp[paper[e]].append(e)
    papers = sorted(byp)
    rng = random.Random(S.SEED)
    d = []
    for _ in range(B):
        smp = [e for pp in (rng.choice(papers) for _ in papers) for e in byp[pp]]
        a, b = S.metrics(pa, ref, smp)["f1"], S.metrics(pb, ref, smp)["f1"]
        if a == a and b == b:
            d.append(a - b)
    d.sort()
    return {"lo": round(d[int(0.025 * len(d))], 4), "hi": round(d[int(0.975 * len(d)) - 1], 4), "n_resamples": len(d)}


def main():
    held, order, lab, src, neb_used = SS.labels()
    subs = SS.subsets(held, order, lab, src)
    raw = {a: {x["episode_id"]: x for x in SS.read(p)} for a, p in SS.ARMS.items()}
    out = {"note": "POST-HOC; not part of the pre-registered analysis", "nebius_labels_used": neb_used, "B": B, "subsets": {}}
    for name in ("main", "broad", "all"):
        ids_all = subs[name]
        res = {}
        for a, b in PAIRS:
            ids = [e for e in ids_all if raw[a].get(e, {}).get("pred") in VALID and raw[b].get(e, {}).get("pred") in VALID]
            ref = {e: lab[e] for e in ids}
            paper = {e: held[e]["paper"] for e in ids}
            pa, pb = S.predicted(raw[a], ref), S.predicted(raw[b], ref)
            ma, mb = S.metrics(pa, ref, ids), S.metrics(pb, ref, ids)
            res[f"{a} - {b}"] = {"n_kept": len(ids), "n_dropped": len(ids_all) - len(ids),
                                 "out_kept": sum(ref[e] == "out_of_scope" for e in ids),
                                 "f1_a": round(ma["f1"], 4), "f1_b": round(mb["f1"], 4), "point": round(ma["f1"] - mb["f1"], 4),
                                 **paired(pa, pb, ref, ids, paper)}
        fin = {a: dict(Counter(raw[a][e].get("finish") or raw[a][e].get("kind_a2") or "?" for e in ids_all
                               if raw[a].get(e, {}).get("pred") not in VALID)) for a in ("base_on_extract", "base_on_direct", "r3_extract")}
        out["subsets"][name] = {"pairs": res, "invalid_by_finish": fin}
        for k, v in res.items():
            print(f"{name:6s} {k:34s} kept {v['n_kept']:4d} (dropped {v['n_dropped']:3d}) "
                  f"F1 {v['f1_a']:.3f} vs {v['f1_b']:.3f}  diff {v['point']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]", flush=True)
        print(f"{name:6s} invalid by finish: {fin}", flush=True)
    (HERE / "POSTHOC_INVALID.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
