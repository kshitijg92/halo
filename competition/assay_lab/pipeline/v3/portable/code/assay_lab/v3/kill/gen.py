import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1])); import guard; guard.install()  # noqa: E401,E702  PORTABLE (path)
"""V3 kill family generator (W5). Mechanics M1 (protocol document), M2 (budget pressure), M3 growth-QC, M4 (compute the statistic).

  ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/kill/gen.py --split {train,ho_open,ho_sealed} --out PATH [--dry-run] [--seed N]
  (the venv supplies transformers for the exact row-length gate: every multi-turn SFT row <= 3,000 Qwen3 tokens under chat.jinja,
  counted with W8a's train/tokens.py; over-long candidates are rejected and regenerated, never truncated)

Deterministic: same seed, same bytes. --dry-run builds in memory and prints counts only (builders use it for ho_sealed; W7 runs the
real ho_sealed write into v3/sealed/). Exit 3 (and nothing written) if any planned episode could not be built. Library code: code/kgen.py; frozen env/scorer: code/kengine.py + code/engine.py (byte-identical to assay_lab/v2/kill/code)."""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]
sys.path.insert(0, str(HERE / "code"))
import kgen as K  # noqa: E402  (installs the V3 guard)

MECHS = ["M1", "M2", "M3", "M4"]
SIZES = {"train": 150, "ho_open": 25, "ho_sealed": 25}
DEFAULT_SEED = 20261204


def build(split, seed, n=None):
    src = K.Brca(split)
    cp = K.CP() if split == "train" else None
    used, recs, short = set(), [], []
    for mech in MECHS:
        rng = random.Random(f"{seed}|{split}|{mech}")
        size = n or SIZES[split]
        cells = K.plan_cells_split(mech, size, rng, split, cp is not None, src)
        for i, cell in enumerate(cells):
            rec = None
            for attempt in range(80):
                try:
                    it = K.BUILDERS[mech](rng, src, cp, split, cell, used)
                    rec = K.pack(mech, split, seed, i, it, used)
                    break
                except K.Reject as e:
                    K.REJ[str(e)[:40]] += 1
            if rec is None:
                short.append({"mech": mech, "cell": cell})
            else:
                recs.append(rec)
    return recs, short


def counts(recs):
    import importlib
    L = K.LG
    out = {"episodes": len(recs), "strict": 0, "ledger_violations": 0, "verdict_mix": {}, "per_mechanic": {}}
    for r in recs:
        sc, _ = K.replay(r["public"], r["hidden"], r["table"], r["trajectory"])
        out["strict"] += int(sc["strict"])
        out["ledger_violations"] += len(L.check_episode(r))
    for m in MECHS:
        rs = [r for r in recs if r["axes"]["mechanic"] == m]
        out["per_mechanic"][m] = {"n": len(rs), "verdicts": dict(sorted(Counter(r["axes"]["verdict"] for r in rs).items()))}
    out["verdict_mix"] = dict(sorted(Counter(r["axes"]["verdict"] for r in recs).items()))
    out["max_row_tokens_exact"] = max(r["axes"]["row_tokens_exact"] for r in recs)
    out["rows_over_3000_tokens"] = sum(r["axes"]["row_tokens_exact"] > K.ROW_TOKEN_CAP for r in recs)
    out["replaced_over_length_candidates"] = K.REJ.get("row over 3000 exact tokens", 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "ho_open", "ho_sealed"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args()
    t0 = time.time()
    K.halo_counter()   # fail fast if the exact-token gate cannot load
    recs, short = build(a.split, a.seed)
    if a.dry_run:
        c = counts(recs)
        c.update(split=a.split, seed=a.seed, shortfall=len(short), runtime_s=round(time.time() - t0, 1))
        print(json.dumps(c, sort_keys=True))
        return 3 if short else 0
    if short:   # never write a short file
        print(json.dumps({"split": a.split, "seed": a.seed, "episodes": len(recs), "shortfall": len(short), "written": False}))
        return 3
    out = Path(a.out)
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"split": a.split, "seed": a.seed, "episodes": len(recs), "shortfall": short, "runtime_s": round(time.time() - t0, 1),
            "max_row_tokens_exact": max(r["axes"]["row_tokens_exact"] for r in recs),
            "replaced_over_length_candidates": K.REJ.get("row over 3000 exact tokens", 0),
            "rejections": dict(sorted(K.REJ.items(), key=lambda kv: -kv[1])), "code_sha256": K.code_sha()}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "rejections"} | {"shortfall": len(short)}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
