"""Prompt builder for the corpus-2 teacher run (PREREG_CORPUS2.md section 5). CPU only, no labels.
  p1 WORKDIR
      -> WORKDIR/prompts_nem_p1.jsonl       Nemotron-3-Ultra (teacher): tasks scope_direct + scope_extract for EVERY selected claim
                                            (inputs_all.jsonl), rendered by ../gateA_methods/build_prompts.render unchanged
                                            (prompt_direct.txt, prompt_extract.txt, rubric.txt unchanged)
         WORKDIR/prompts_base_val_p1.jsonl  base Qwen3-8B: the same two tasks for the VAL claims only (inputs_val.jsonl); its
                                            records are byte-identical to the corresponding Nemotron records
         WORKDIR/spec_val_base_p1.json, spec_val_base_p2.json   Modal job specs (run_gen_c2.py, seed BASE_SEED,
                                            output /vol/out/corpus2_pool_<WORKDIR tag>, flat as methods_dev's)
      Records {id '<task>|<claim_id>|1', task, episode_id (= claim id), attempt 1, messages}: the schema run_gen.py and
      gatea_baseten.py read; input-file order, direct then extract per claim.
  p2 P1PROMPTS.jsonl GEN1.jsonl OUT.jsonl HASHFILE
      the single retry round from ONE model's attempt 1: ../methods_dev/build_prompts_dev.p2 imported unchanged (the Methods
      test's retry messages; only unreadable replies -- empty / no_json / bad_json / schema -- are retried; budget-stop rows are
      not). Writes HASHFILE (sha256 of OUT, relative path)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

sys.path.insert(0, str(C2.GM))
import build_prompts as BP  # noqa: E402  (unchanged: render)

sys.path.insert(0, str(C2.MD))
import build_prompts_dev as BPD  # noqa: E402  (unchanged: p2)

TASKS = ("scope_direct", "scope_extract")
RUN_GEN = C2.H / "run_gen_c2.py"


def records(inputs):
    assert len({r["claim_id"] for r in inputs}) == len(inputs) and all(r["episode_id"] == r["claim_id"] for r in inputs)
    rows = []
    for inp in inputs:
        for task in TASKS:
            rows.append({"id": f"{task}|{inp['claim_id']}|1", "task": task, "episode_id": inp["claim_id"], "attempt": 1,
                         "messages": [{"role": "user", "content": BP.render(task, inp)}]})
    return rows


def spec(label, prompts, vol_dir):
    return [{"cmd": ["PY", "-u", "-I", "-B", str(RUN_GEN), "--label", label, "--out", vol_dir, "--prompts", str(prompts),
                     "--seed", str(C2.BASE_SEED)], "cwd": "/tmp", "limit": 7200, "stall": 3000}]


def p1(work):
    w = C2.guard_path(work).resolve()
    nem = records(C2.read(w / "inputs_all.jsonl"))
    base = records(C2.read(w / "inputs_val.jsonl"))
    by_id = {r["id"]: r for r in nem}
    assert all(by_id[r["id"]] == r for r in base), "base records must equal the Nemotron records for the same claims"
    C2.write(w / "prompts_nem_p1.jsonl", nem)
    C2.write(w / "prompts_base_val_p1.jsonl", base)
    for lab, pr in ((C2.LABEL_BASE_P1, w / "prompts_base_val_p1.jsonl"), (C2.LABEL_BASE_P2, w / "prompts_base_val_p2.jsonl")):
        C2.write_json(w / f"spec_{lab}.json", spec(lab, pr, C2.vol_dir(w)))
    st = {"nem_p1_records": len(nem), "nem_p1_by_task": dict(Counter(r["task"] for r in nem)),
          "base_val_p1_records": len(base), "base_val_p1_by_task": dict(Counter(r["task"] for r in base)),
          "nem_p1_chars_median": sorted(len(r["messages"][0]["content"]) for r in nem)[len(nem) // 2] if nem else None,
          "nem_p1_chars_max": max((len(r["messages"][0]["content"]) for r in nem), default=None),
          "teacher_cost_expected_usd": round(len(nem) * C2.COST_PER_CALL, 2),
          "teacher_gate_headroom_usd": round(len(nem) * C2.GATE_PER_RECORD, 2)}
    C2.write_json(w / "prompt_stats.json", st)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "p1":
        p1(a[1])
    elif len(a) == 5 and a[0] == "p2":
        BPD.p2(*a[1:5])
    else:
        raise SystemExit(__doc__)
