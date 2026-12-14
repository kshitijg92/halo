"""V4 lever 3: extra kill TRAINING episodes from V3's own kill generator (assay_lab/v3/kill/code/kgen.py, imported unchanged), with new
seeds, train split only (kgen.Brca('train') keeps the ledger's train lines; CP train plates), weighted to the weak subtypes named in
FIT_DIAGNOSIS.md §5.3. Nothing under v3/ is written.

Pool: for each seed in SEEDS and each mechanic in M1, M2, M3, V3's train cell plan (kgen.plan_cells_split, 150 cells), built exactly as
v3/kill/gen.py build() does, except that the near-duplicate set `used` starts with the dedup keys of V3's 600 kill training episodes and
grows across seeds (so no new episode repeats a V3 condition or another new one). M4 is not extended (its probe failures were the
over-cap `pooled` items and one `gr_counts`).
Selection (deterministic, random.Random(SELECT_SEED)): per mechanic, QUOTA episodes; WEAK share from the weak class, the rest from the
others; inside each class, round-robin over verdicts so each class stays near a third per verdict.
  M1 weak = count terms (inhibitory, cytotoxic)          [B3: negated count terms fail 26/45]
  M2 weak = single, single_cp, skip_a/b/d, or2             [C: 1-action plans under budget 1-2]
  M3 weak = QC forms percent and doublings                [B4: failing-QC strict 0/15 for % and doublings]
Output: --out FILE (un-reworded episodes, V3 kill train format) + FILE.meta.json. Wording is applied afterwards by
v3/wording/rerender.py --mode train (unchanged; train-pool strings only, chosen by a hash of episode_id).
Run: <py> -I -B gen_kill_extra.py --out <file>"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
V3 = LAB / "v3"
sys.path.insert(0, str(V3 / "kill/code"))
import kgen as K  # noqa: E402  (installs the V3 guard; V3's kill generator, unchanged)

SEEDS = (20261206, 20261207, 20261208)
MECHS = ("M1", "M2", "M3")
PLAN_N = 150
QUOTA = {"M1": 200, "M2": 200, "M3": 200}
WEAK_SHARE = 0.6
SELECT_SEED = 20261206
V3_KILL_TRAIN = V3 / "kill/train.jsonl"
V3_KILL_TRAIN_SHA = "5c90ef83cb924cd64f9b217bf71539a3a71f5d8c93437190ebeb9a013e5017df"


def weak(ep):
    h, m = ep["hidden"], ep["axes"]["mechanic"]
    if m == "M1":
        return h["term"] in ("inhibitory", "cytotoxic")
    if m == "M2":
        return str(h.get("subtype", "")).split("|")[0] in ("single", "single_cp", "skip_a", "skip_b", "skip_d", "or2")
    if m == "M3":
        return (h.get("qc") or {}).get("form") in ("percent", "doublings")
    return False


def tup(x):
    return tuple(tup(y) for y in x) if isinstance(x, list) else x


def build_pool(used):
    src, cp = K.Brca("train"), K.CP()
    recs, short = [], []
    for seed in SEEDS:
        for mech in MECHS:
            rng = random.Random(f"{seed}|train|{mech}")
            cells = K.plan_cells_split(mech, PLAN_N, rng, "train", True, src)
            for i, cell in enumerate(cells):
                rec = None
                for _ in range(80):
                    try:
                        it = K.BUILDERS[mech](rng, src, cp, "train", cell, used)
                        rec = K.pack(mech, "train", seed, i, it, used)
                        break
                    except K.Reject as e:
                        K.REJ[str(e)[:40]] += 1
                if rec is None:
                    short.append({"seed": seed, "mech": mech, "i": i})
                else:
                    recs.append(rec)
    return recs, short


def select(pool):
    rng = random.Random(SELECT_SEED)
    out = []
    for mech in MECHS:
        eps = [e for e in pool if e["axes"]["mechanic"] == mech]
        n_weak = round(QUOTA[mech] * WEAK_SHARE)
        for is_weak, n in ((True, n_weak), (False, QUOTA[mech] - n_weak)):
            by_v = defaultdict(list)
            for e in eps:
                if weak(e) == is_weak:
                    by_v[e["hidden"]["verdict"]].append(e)
            for v in by_v:
                rng.shuffle(by_v[v])
            got, keys = [], sorted(by_v)
            while len(got) < n and any(by_v[v] for v in keys):
                for v in keys:
                    if by_v[v] and len(got) < n:
                        got.append(by_v[v].pop())
            if len(got) < n:
                raise SystemExit(f"{mech} weak={is_weak}: only {len(got)} of {n} available")
            out += got
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    import hashlib
    raw = V3_KILL_TRAIN.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == V3_KILL_TRAIN_SHA, "v3/kill/train.jsonl sha256"
    v3eps = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    used = {tup(k) for e in v3eps for k in e["hidden"]["dedup_keys"]}
    n_used0 = len(used)
    v3_lines = {u["value"] for e in v3eps for u in e["units"] if u["type"] == "cell_line"}
    K.halo_counter()
    pool, short = build_pool(used)
    ids = [e["episode_id"] for e in pool]
    assert len(set(ids)) == len(ids) and not set(ids) & {e["episode_id"] for e in v3eps}, "episode id collision"
    sel = select(pool)
    # every selected episode replays strict through the frozen env (K.replay) and uses train lines only
    for e in sel:
        sc, _ = K.replay(e["public"], e["hidden"], e["table"], e["trajectory"])
        assert sc["strict"], e["episode_id"]
        assert e["split"] == "train"
    lines_new = {u["value"] for e in sel for u in e["units"] if u["type"] == "cell_line"}
    lab = K.LG.load()["brca_lines"]
    assert all(lab.get(l) == "train" for l in lines_new), "a non-train BRCA line"
    sel.sort(key=lambda e: e["episode_id"])
    Path(a.out).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in sel))
    meta = {"tool": "assay_lab/v4/build/gen_kill_extra.py", "seeds": SEEDS, "mechanics": MECHS, "plan_n": PLAN_N, "quota": QUOTA,
            "weak_share": WEAK_SHARE, "select_seed": SELECT_SEED, "pool": len(pool), "shortfall": short, "selected": len(sel),
            "used_from_v3": n_used0, "kgen_code_sha256": K.code_sha(),
            "selected_by_mech_weak_verdict": {f"{m}|{w}|{v}": n for (m, w, v), n in sorted(Counter(
                (e["axes"]["mechanic"], weak(e), e["hidden"]["verdict"]) for e in sel).items())},
            "selected_by_subtype": dict(sorted(Counter(f"{e['axes']['mechanic']}|{e['hidden'].get('subtype')}" for e in sel).items())),
            "new_lines_not_in_v3_kill_train": sorted(lines_new - v3_lines), "all_lines_train_split": True,
            "rejections": dict(K.REJ.most_common())}     # no run time or date: the file is pinned byte for byte
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta[k] for k in ("pool", "selected", "used_from_v3")}), "shortfall", len(short),
          "runtime_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
