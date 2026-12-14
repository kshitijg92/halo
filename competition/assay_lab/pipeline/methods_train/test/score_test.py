"""Methods-test scorer (TEST_PROTOCOL.md section 5). Reuses run1/score_run1.py's predicted / metrics / verbatim / paired
paper-clustered bootstrap (B=10,000, seed 20261208) unchanged; only the reference comes from keys/KEY_<name>.json.
Added here (not in score_run1): a 95% paper-clustered bootstrap CI for each arm's own F1 (same B and seed, its own resample stream)
and each arm's mean new tokens per reply (preds' new_tokens field, over records that have it).
Usage: score_test.py OUT.json --key NAME [--key NAME ...] --arm NAME=PREDS.jsonl [...] --pair A,B [...]   |   score_test.py selftest"""
import sys
sys.dont_write_bytecode = True
import argparse, json  # noqa: E401,E402
from pathlib import Path  # noqa: E402
T = Path(__file__).resolve().parent
sys.path.insert(0, str(T.parent / "run1"))
import score_run1 as S  # noqa: E402
PAPER = json.load(open(T / "keys/paper_of_episode.json"))


def ref_from_key(name):
    lab = json.load(open(T / f"keys/KEY_{name}.json"))["labels"]
    return dict(lab), {e: PAPER[e] for e in lab}


def arm_ci_and_tokens(kind, arms):
    import random
    from collections import defaultdict
    ref, paper = ref_from_key(kind)
    ids = sorted(ref); byp = defaultdict(list)
    for e in ids:
        byp[paper[e]].append(e)
    papers = sorted(byp)
    P, tok = {}, {}
    for name, path in arms.items():
        preds = {x["episode_id"]: x for x in S.read(path)}
        P[name] = S.predicted(preds, ref)
        t = [preds[e]["new_tokens"] for e in ids if e in preds and isinstance(preds[e].get("new_tokens"), (int, float))]
        tok[name] = {"mean_new_tokens": round(sum(t) / len(t), 1) if t else None, "n_with_tokens": len(t)}
    rng = random.Random(S.SEED); f1 = {a: [] for a in arms}
    for _ in range(S.B):
        smp = [e for pp in (rng.choice(papers) for _ in papers) for e in byp[pp]]
        for a in arms:
            v = S.metrics(P[a], ref, smp)["f1"]
            if v == v:
                f1[a].append(v)
    out = {}
    for a in arms:
        d = sorted(f1[a])
        out[a] = {"f1_lo": round(d[int(0.025 * len(d))], 4), "f1_hi": round(d[int(0.975 * len(d)) - 1], 4), "n_resamples": len(d), **tok[a]}
    return out


def run(out, keys, arms, pairs):
    S.reference = ref_from_key                       # the only change to score_run1's pipeline
    res = {"scorer": "methods_train/test/score_test.py over run1/score_run1.py", "keys": {}}
    for k in keys:
        res["keys"][k] = S.score(k, arms, pairs)
        for a, v in arm_ci_and_tokens(k, arms).items():
            res["keys"][k]["arms"][a].update(v)
    json.dump(res, open(out, "w"), indent=1)
    return res


def selftest():
    S.selftest()
    import tempfile, os  # noqa: E401
    lab = json.load(open(T / "keys/KEY_P.json"))["labels"]
    with tempfile.TemporaryDirectory() as d:
        perfect = os.path.join(d, "perfect.jsonl"); flip = os.path.join(d, "flip.jsonl")
        with open(perfect, "w") as f:
            for e, v in lab.items(): f.write(json.dumps({"episode_id": e, "pred": v}) + "\n")
        with open(flip, "w") as f:
            for e, v in lab.items(): f.write(json.dumps({"episode_id": e, "pred": "in_scope"}) + "\n")
        r = run(os.path.join(d, "o.json"), ["P"], {"perfect": perfect, "flip": flip}, [("perfect", "flip")])["keys"]["P"]
    assert r["arms"]["perfect"]["f1"] == 1.0 and r["arms"]["flip"]["tp"] == 0 and r["n_scored"] == 163, r["arms"]
    assert r["pairs"]["perfect - flip"]["f1"]["lo"] > 0.9
    assert r["arms"]["perfect"]["f1_lo"] == 1.0 and r["arms"]["perfect"]["mean_new_tokens"] is None
    print("score_test selftest ok")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); raise SystemExit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--key", action="append", required=True)
    ap.add_argument("--arm", action="append", default=[]); ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm); pairs = [tuple(x.split(",")) for x in a.pair]
    for p in pairs:
        assert p[0] in arms and p[1] in arms, p
    run(a.out, a.key, arms, pairs)
