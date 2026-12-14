"""Mix Methods SFT rows with general-ability replay rows, as V3T mixed tool-use rehearsal into V3 (mix_v3t.py scheme). CPU, stdlib.
Usage:
  mix_replay.py mix --methods TRAIN.jsonl [TRAIN2.jsonl ...] --out MIXED.jsonl --student qwen3|ministral3|nemotron_h|gemma4
                    [--replay v3t|v3tc|PATH] [--replay-rows K] [--per-device 1 --grad-accum 16 --gpus 1 --passes 2]
                    [--allow-foreign-replay]
  mix_replay.py selftest
REPLAY default: V3T's own rehearsal file (v3/tooluse_fix/rows/tooluse_rehearsal.jsonl, 1,993 rows, sha 0ccde9cb...), as the
brief says to reuse V3T's mix; `v3tc` = the A3-draft cleaned file (1,800 rows, function-name overlaps with BFCL removed, AMENDMENT
V3T A2). Those rows' targets are BASE QWEN3-8B's own outputs under Qwen3's tool template: for any other student they are not
rehearsal but distillation from Qwen, so the script refuses them unless --allow-foreign-replay (the student's own targets must be
regenerated first: STUDENTS.md, "Replay for other students").
Scheme (as mix_v3t.py): Methods rows keep their order; replay rows go to random.Random(SEED).sample(range(N), K) slots in
rng.shuffle order; deleting the replay lines gives back the Methods file byte for byte (asserted). Halo reshuffles with the run seed.
Report: rows, row tokens and trained tokens per source (replay: the per-row counts in its .meta.jsonl, measured with Halo's Qwen3
tokenisation; Methods: make_sft.py's counts), replay share by row tokens and by trained tokens, and the schedule:
updates_per_pass = ceil(ceil(rows / (per_device x gpus)) / grad_accum) (schedule_v3.py's formula with this run's constants)."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_train")
import common_mt as C  # noqa: E402

SEED = 20261215
REPLAY = {"v3t": C.V3T_REHEARSAL, "v3tc": C.V3TC_REHEARSAL}
REPLAY_SHA = {"v3t": "0ccde9cbacaa0592cf0c00bfb7b3bc3cf247aad537804ec4707e8f4eb7556f6e",
              "v3tc": "ebfdcf15fd17b1471da780a1951afa4a44d6c818240abe803f2339e5036f672a"}


def schedule(n_rows, per_device, grad_accum, gpus, passes):
    upp = math.ceil(math.ceil(n_rows / (per_device * gpus)) / grad_accum)
    return {"rows": n_rows, "effective_batch": per_device * grad_accum * gpus, "updates_per_pass": upp,
            "max_steps": math.ceil(upp * passes), "passes": passes, "save_steps": math.ceil(upp / 2)}


def mix(methods_files, out, student, replay="v3t", replay_rows=None, per_device=1, grad_accum=16, gpus=1, passes=2.0,
        allow_foreign=False, seed=SEED):
    rp = Path(REPLAY.get(replay, replay))
    if replay in REPLAY:
        assert C.sha_file(rp) == REPLAY_SHA[replay], f"{rp} is not the pinned {replay} file"
    if student != "qwen3" and replay in REPLAY and not allow_foreign:
        raise SystemExit(f"{replay} replay rows hold base Qwen3-8B's outputs in Qwen3's tool template; for {student} regenerate them "
                         "with the student's own base model first (or pass --allow-foreign-replay to mix them knowingly)")
    m_lines, m_meta = [], []
    for p in methods_files:
        m_lines += [x for x in Path(p).read_text(encoding="utf-8").split("\n") if x]
        m_meta += C.read(str(p) + ".meta.jsonl")
    assert len(m_lines) == len(m_meta)
    r_lines = [x for x in rp.read_text(encoding="utf-8").split("\n") if x]
    r_meta = C.read(str(rp) + ".meta.jsonl")
    assert len(r_lines) == len(r_meta)
    rng = random.Random(seed)
    if replay_rows is not None and replay_rows < len(r_lines):
        pick = sorted(rng.sample(range(len(r_lines)), replay_rows))
        r_lines, r_meta = [r_lines[i] for i in pick], [r_meta[i] for i in pick]
    assert not set(r_lines) & set(m_lines)
    k, n = len(r_lines), len(m_lines) + len(r_lines)
    slots = set(rng.sample(range(n), k))
    order = list(range(k))
    rng.shuffle(order)
    lines, src, mi, ri = [], [], 0, 0
    for pos in range(n):
        if pos in slots:
            lines.append(r_lines[order[ri]])
            src.append(("replay", order[ri]))
            ri += 1
        else:
            lines.append(m_lines[mi])
            src.append(("methods", mi))
            mi += 1
    back = [x for x, s in zip(lines, src) if s[0] == "methods"]
    assert back == m_lines, "deleting the replay lines does not give back the Methods rows"
    Path(out).write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    meta = [dict((m_meta if s == "methods" else r_meta)[i], mix_pos=p, source=s) for p, (s, i) in enumerate(src)]
    C.write(str(out) + ".meta.jsonl", meta)
    tok = {"methods": {"row": sum(m["row_tokens"] for m in m_meta), "trained": sum(m["target_tokens"] for m in m_meta)},
           "replay": {"row": sum(m["row_tokens"] for m in r_meta), "trained": sum(m["trained_tokens"] for m in r_meta)}}
    share = {"row_tokens": round(tok["replay"]["row"] / (tok["replay"]["row"] + tok["methods"]["row"]), 4),
             "trained_tokens": round(tok["replay"]["trained"] / (tok["replay"]["trained"] + tok["methods"]["trained"]), 4)}
    man = {"tool": "assay_lab/methods_train/mix_replay.py", "tool_sha256": C.sha_file(__file__), "seed": seed, "student": student,
           "methods_files": {str(p): C.sha_file(p) for p in methods_files}, "replay_file": str(rp), "replay_sha256": C.sha_file(rp),
           "rows": {"methods": len(m_lines), "replay": k, "total": n}, "tokens": tok, "replay_share": share,
           "v3t_reference_share": {"row_tokens": 0.0729, "trained_tokens": round(241439 / (241439 + 988075), 4)},
           "out": str(out), "out_sha256": C.sha_file(out), "schedule": schedule(n, per_device, grad_accum, gpus, passes),
           "max_row_tokens": {"methods": max((m["row_tokens"] for m in m_meta), default=0), "replay": max((m["row_tokens"] for m in r_meta), default=0)}}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def selftest():
    W = C.HERE / "selftest_mix"
    if W.exists():
        shutil.rmtree(W)
    W.mkdir()
    try:
        rows = [{"messages": [{"role": "user", "content": f"prompt {i}"}, {"role": "assistant", "content": "{}"}]} for i in range(50)]
        C.write(W / "m.jsonl", rows)
        C.write(W / "m.jsonl.meta.jsonl", [{"episode_id": f"e{i}", "row_tokens": 4500, "target_tokens": 300} for i in range(50)])
        man = mix([W / "m.jsonl"], W / "mixed.jsonl", "qwen3", "v3t", replay_rows=20)
        assert man["rows"] == {"methods": 50, "replay": 20, "total": 70}, man["rows"]
        assert 0 < man["replay_share"]["row_tokens"] < man["replay_share"]["trained_tokens"] < 1, man["replay_share"]
        assert man["schedule"]["updates_per_pass"] == math.ceil(70 / 16)
        full = mix([W / "m.jsonl"], W / "mixed2.jsonl", "qwen3", "v3t")
        assert full["rows"]["replay"] == 1993 and full["tokens"]["replay"]["trained"] == 241439, full["tokens"]
        try:
            mix([W / "m.jsonl"], W / "mixed3.jsonl", "ministral3", "v3t")
            raise AssertionError("foreign replay must be refused")
        except SystemExit:
            pass
        summ = {"small": {k: man[k] for k in ("rows", "replay_share", "schedule")}, "full_v3t_replay_tokens": full["tokens"]["replay"],
                "result": "ok"}
    finally:
        shutil.rmtree(W, ignore_errors=True)
    (C.HERE / "SELFTEST_MIX_REPLAY.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    print("mix_replay selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("mix")
    b.add_argument("--methods", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--student", required=True, choices=["qwen3", "ministral3", "nemotron_h", "gemma4"])
    b.add_argument("--replay", default="v3t")
    b.add_argument("--replay-rows", type=int)
    b.add_argument("--per-device", type=int, default=1)
    b.add_argument("--grad-accum", type=int, default=16)
    b.add_argument("--gpus", type=int, default=1)
    b.add_argument("--passes", type=float, default=2.0)
    b.add_argument("--allow-foreign-replay", action="store_true")
    a = ap.parse_args()
    man = mix(a.methods, a.out, a.student, a.replay, a.replay_rows, a.per_device, a.grad_accum, a.gpus, a.passes, a.allow_foreign_replay)
    print(json.dumps({k: man[k] for k in ("rows", "tokens", "replay_share", "schedule")}, indent=1))


if __name__ == "__main__":
    main()
