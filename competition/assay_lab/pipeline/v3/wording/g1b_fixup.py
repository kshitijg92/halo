"""Move held-out eval renders off the near-duplicates the gate's G1b finds at the episode level.

The gate compares every train-side claim (builder episodes, train_wording renders, registry train strings) with every
eval-side claim (eval_wording renders, registry eval strings) after normalisation. rerender.py already keeps each eval
render distinct from its own episode's train claims; this loop handles the remaining cross-episode cases: it runs the
gate's own pools() in-process (nothing written under gate/), finds flagged eval renders, raises their retry start in
wording/eval_retry.json and re-renders the affected files, until no flag is left. After MOVE_TRAIN_AFTER moves of the
same eval render (a short train claim whose 5-grams are mostly drug / cell-line fills collides with any eval sentence
that names the same pair), the flagged train partner is moved instead when it is a W2 train_wording render
("train:<source episode id>" in the same file; train.jsonl renders take it too). Deterministic: same inputs,
same eval_retry.json, same outputs. Counts and ids only are printed.

  python3 -I -B wording/g1b_fixup.py [--max-rounds 12] [--keep-original <episode_ids file>]
"""
import sys

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
import argparse  # noqa: E402
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.argv, _argv = ["run_gates"], sys.argv
sys.path.insert(0, str(V3 / "gate"))
import run_gates as RG  # noqa: E402  (gate module: guard installed by its own import chain)

sys.argv = _argv
sys.modules.pop("common", None)
sys.path.insert(0, str(V3 / "wording"))
import g1b_replica as GR  # noqa: E402

ALSO = {"v2": "public.prompt", "kill": "public.prompt,strings_render[].slots.claim"}
RETRY = V3 / "wording/eval_retry.json"
REND = V3 / "wording/rendered"


def flags():
    """(eval label, train label, normalised train text) for every G1b flag, and the rendered records."""
    files = RG.C.family_files(V3)
    eps, _ = RG.load_inputs(files)
    rendered, _ = RG.load_rendered(REND)
    reg = RG.load_registry([])
    tr, ev = RG.pools(reg, eps + rendered)
    tk, tl, ek, el = list(tr), list(tr.values()), list(ev), list(ev.values())
    pairs = [(el[j], tl[i], tk[i]) for j, i, _ in GR.kit_flags(tk, ek)]
    pairs += [(el[i], tl[j], tk[j]) for j, i, _ in GR.kit_flags(ek, tk) if i is not None]
    return pairs, rendered


def src_index(rendered):
    """rendered episode_id -> (family, split file, source episode id, render kind, normalised claim)"""
    out = {}
    for fam in RG.C.FAMILIES:
        for split in ("train", "ho_open"):
            src = V3 / fam / f"{split}.jsonl"
            if not src.is_file():
                continue
            for line in src.read_text().splitlines():
                if not line.strip():
                    continue
                sid = json.loads(line)["episode_id"]
                if split == "train":
                    out[("train", sid)] = (fam, split, sid)
                else:
                    for rk in ("train_wording", "eval_wording"):
                        out[(rk, hashlib.sha256(f"{sid}/{rk}".encode()).hexdigest()[:24])] = (fam, split, sid)
    return out


MOVE_TRAIN_AFTER = 3  # eval moves of one episode before its flagged train partner (a W2 train render) is moved instead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--keep-original", default=None,
                    help="the same episode_ids file given to rerender.py (passed through; kept train claims are not moved)")
    a = ap.parse_args()
    keep = set()
    if a.keep_original:
        keep = {x.strip() for x in Path(a.keep_original).read_text().splitlines() if x.strip() and not x.startswith("#")}
    retry = json.loads(RETRY.read_text()) if RETRY.exists() else {}
    idx = None
    for rnd in range(a.max_rounds):
        pairs, rendered = flags()
        if not pairs:
            print(json.dumps({"round": rnd, "g1b_flags": 0, "retry_entries": len(retry)}))
            return 0
        if idx is None:
            idx = src_index(rendered)
        rec_by = {}
        for r in rendered:
            rec_by.setdefault(r["episode_id"], []).append(r)
        todo, other, moved = set(), [], {"eval": 0, "train": 0}
        for e_lab, t_lab, t_text in pairs:
            rid = e_lab.split(":", 1)[1] if e_lab.startswith("episode:") else None
            if rid is None or ("eval_wording", rid) not in idx:
                other.append(e_lab)
                continue
            fam, split, sid = idx[("eval_wording", rid)]
            used = json.loads((V3 / "wording/eval_retry_used" / f"{fam}_ho_open.json").read_text())
            if used.get(sid, 0) >= MOVE_TRAIN_AFTER and t_lab.startswith("episode:"):
                tid = t_lab.split(":", 1)[1]
                hit = [r for r in rec_by.get(tid, []) if r.get("render") == "train_wording"
                       and RG.TN.normalise(r["public"]["claim"]) == t_text]
                key = ("train", tid) if ("train", tid) in idx else ("train_wording", tid)
                if hit and key in idx and idx[key][2] not in keep:
                    tfam, tsplit, tsid = idx[key]
                    retry["train:" + tsid] = retry.get("train:" + tsid, 0) + 1
                    todo.add((tfam, tsplit))
                    moved["train"] += 1
                    continue
            retry[sid] = used.get(sid, 0) + 1
            todo.add((fam, split))
            moved["eval"] += 1
        print(json.dumps({"round": rnd, "g1b_flags": len(pairs), "moved": moved, "files": sorted(f"{f}/{s}" for f, s in todo),
                          "flags_not_on_an_eval_render": other}))
        if not todo:
            return 1
        RETRY.write_text(json.dumps(retry, sort_keys=True, indent=0))
        for fam, split in sorted(todo):
            cmd = ["python3", "-I", "-B", str(V3 / "wording/rerender.py"), "--mode", "train" if split == "train" else "heldout",
                   "--in", str(V3 / fam / f"{split}.jsonl"), "--out", str(REND / f"{fam}_{split}.jsonl"),
                   "--eval-retry", str(RETRY)]
            if fam in ALSO:
                cmd += ["--also", ALSO[fam]]
            if a.keep_original:
                cmd += ["--keep-original", a.keep_original]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print(json.dumps({"stopped_after_rounds": a.max_rounds}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
