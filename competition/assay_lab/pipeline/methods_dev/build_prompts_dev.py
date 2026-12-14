"""Prompt builder for the dev prompt test (PREREG_DEV.md). CPU only, no labels.
  p1 SUBSET MODEL OUT.jsonl
      SUBSET in {dev, ext}; MODEL nem -> tasks scope_direct, scope_extract (the frozen Methods-test prompts, rendered by
      ../gateA_methods/build_prompts.render unchanged); MODEL base -> the same two plus scope_bind (prompt_bind.txt).
      Records {id '<task>|<dev_id>|1', task, episode_id (= dev id), attempt 1, messages}, the schema run_gen.py and
      gatea_baseten.py read; input-file order, tasks interleaved per claim.
  p2 P1PROMPTS.jsonl GEN1.jsonl OUT.jsonl HASHFILE
      the single retry round from ONE model's attempt 1, exactly as ../gateA_methods/build_prompts.p2 (same retry messages,
      imported), with scope_bind parsed by parse_dev.parse_bind. Budget-stop rows are not retried. Writes HASHFILE."""
import sys
sys.dont_write_bytecode = True
import os  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402
import parse_dev as PD  # noqa: E402

sys.path.insert(0, str(D.GM))
import build_prompts as BP  # noqa: E402  (unchanged: render, RETRY, RETRY_EMPTY)

TASKS = {"nem": ("scope_direct", "scope_extract"), "base": ("scope_direct", "scope_extract", "scope_bind")}
BIND = D.HERE / "prompt_bind.txt"


def render(task, inp):
    if task in ("scope_direct", "scope_extract"):
        return BP.render(task, inp)
    assert task == "scope_bind"
    t = BIND.read_text(encoding="utf-8")
    assert t.count("{{CLAIM}}") == 1 and t.count("{{PAPER}}") == 1 and "{{RUBRIC}}" not in t
    t = t.replace("{{CLAIM}}", "\u0000CLAIM\u0000").replace("{{PAPER}}", "\u0000PAPER\u0000")
    return t.replace("\u0000CLAIM\u0000", inp["claim_text"]).replace("\u0000PAPER\u0000", inp["paper_text"])


def p1(subset, model, out):
    assert subset in ("dev", "ext") and model in TASKS
    inputs = D.read(D.HERE / f"inputs_{subset}.jsonl")
    assert len({r["dev_id"] for r in inputs}) == len(inputs) and all(r["episode_id"] == r["dev_id"] for r in inputs)
    rows = []
    for inp in inputs:
        for task in TASKS[model]:
            rows.append({"id": f"{task}|{inp['dev_id']}|1", "task": task, "episode_id": inp["dev_id"], "attempt": 1,
                         "messages": [{"role": "user", "content": render(task, inp)}]})
    D.write(out, rows)
    print("p1", subset, model, len(rows), dict(Counter(r["task"] for r in rows)))


def p2(p1_prompts, gen1, out, hashfile):
    first = {r["id"]: r for r in D.read(p1_prompts)}
    rows, n_budget = [], 0
    for g in D.read(gen1):
        assert g["attempt"] == 1 and g["id"] in first, g["id"]
        if g.get("budget_stop"):
            n_budget += 1
            continue
        kind, msg = PD.parse(g["task"], g["visible"])[:2]
        if kind not in PD.RETRY_KINDS:
            continue
        retry = BP.RETRY_EMPTY if kind == "empty" else BP.RETRY.format(msg=msg)
        msgs = first[g["id"]]["messages"] + [{"role": "assistant", "content": g["visible"]}, {"role": "user", "content": retry}]
        rows.append({"id": f"{g['task']}|{g['episode_id']}|2", "task": g["task"], "episode_id": g["episode_id"], "attempt": 2,
                     "retry_of_kind": kind, "messages": msgs})
    D.write(out, rows)
    rel = os.path.relpath(Path(out).resolve(), Path(hashfile).resolve().parent)
    Path(hashfile).write_text(f"{D.sha_file(out)}  {rel}\n")
    print("p2 retry prompts", len(rows), dict(Counter((r["task"], r["retry_of_kind"]) for r in rows)),
          "budget-stop rows not retried:", n_budget)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "p1":
        p1(a[1], a[2], a[3])
    elif len(a) == 5 and a[0] == "p2":
        p2(*a[1:5])
    else:
        raise SystemExit(__doc__)
