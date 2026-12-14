"""Prompt builder for the Methods-scope arms (PREREG_METHODS.md). CPU only, no labels.
  p1 INPUTS.jsonl OUT.jsonl
      -> one record per episode per task, tasks scope_direct and scope_extract, ids '<task>|<episode_id>|1', interleaved
         (episode order of casestudy_episodes.jsonl; for each episode direct then extract). Records: {id, task, episode_id,
         attempt, messages}, the schema run_gen.py and gatea_baseten.py read.
  p2 P1PROMPTS.jsonl GEN1.jsonl OUT.jsonl HASHFILE
      -> the single retry round, built from ONE model's attempt-1 generations: every record whose visible reply gives no
         readable decision (parse kind in parse_m.RETRY_KINDS: empty / no_json / bad_json / schema) gets messages =
         [attempt-1 user prompt, attempt-1 visible reply, a fixed retry message]. Budget-stop rows are NOT retried here (rerun
         nem_p1 instead: settled calls replay from the ledger cache). Writes HASHFILE (sha256 of OUT, relative path) for the launcher.
The same p1 file goes to Qwen3-8B and to Nemotron-3-Ultra."""
import sys
sys.dont_write_bytecode = True
import os  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C  # noqa: E402
import parse_m as PM  # noqa: E402

H = C.HERE
TASKS = ("scope_direct", "scope_extract")
TEMPLATE = {"scope_direct": H / "prompt_direct.txt", "scope_extract": H / "prompt_extract.txt"}
RUBRIC = H / "rubric.txt"
RETRY = ("Your reply above could not be used: {msg}. Reply again with exactly one JSON object in the format described in my "
         "first message, and nothing else.")
RETRY_EMPTY = ("Your reply above could not be used: it had no final answer (the reasoning did not finish within the length "
               "limit). Keep your reasoning short. Reply with exactly one JSON object in the format described in my first message, "
               "and nothing else.")


def render(task, inp):
    t = TEMPLATE[task].read_text(encoding="utf-8")
    for ph in ("{{RUBRIC}}", "{{CLAIM}}", "{{PAPER}}"):
        assert t.count(ph) == (0 if (ph == "{{RUBRIC}}" and task == "scope_extract") else 1), (task, ph)
    t = t.replace("{{RUBRIC}}", RUBRIC.read_text(encoding="utf-8").strip())
    # claim and paper text go in last so no placeholder can be injected from paper text
    t = t.replace("{{CLAIM}}", "\u0000CLAIM\u0000").replace("{{PAPER}}", "\u0000PAPER\u0000")
    return t.replace("\u0000CLAIM\u0000", inp["claim_text"]).replace("\u0000PAPER\u0000", inp["paper_text"])


def p1(inputs, out):
    inp = {r["episode_id"]: r for r in C.read(inputs)}
    assert len(inp) == 163
    rows = []
    for e in C.episodes():
        eid = e["episode_id"]
        for task in TASKS:
            rows.append({"id": f"{task}|{eid}|1", "task": task, "episode_id": eid, "attempt": 1,
                         "messages": [{"role": "user", "content": render(task, inp[eid])}]})
    C.write(out, rows)
    print("p1 prompts", len(rows), dict(Counter(r["task"] for r in rows)))


def parse(task, visible):
    return (PM.parse_direct if task == "scope_direct" else PM.parse_extract)(visible)


def p2(p1_prompts, gen1, out, hashfile):
    first = {r["id"]: r for r in C.read(p1_prompts)}
    rows, n_budget = [], 0
    for g in C.read(gen1):
        assert g["attempt"] == 1 and g["id"] in first, g["id"]
        if g.get("budget_stop"):  # never answered: not a format failure. Rerunning nem_p1 replays settled calls from the ledger.
            n_budget += 1
            continue
        kind, msg = parse(g["task"], g["visible"])[:2]
        if kind not in PM.RETRY_KINDS:
            continue
        retry = RETRY_EMPTY if kind == "empty" else RETRY.format(msg=msg)
        msgs = first[g["id"]]["messages"] + [{"role": "assistant", "content": g["visible"]}, {"role": "user", "content": retry}]
        rows.append({"id": f"{g['task']}|{g['episode_id']}|2", "task": g["task"], "episode_id": g["episode_id"], "attempt": 2,
                     "retry_of_kind": kind, "messages": msgs})
    C.write(out, rows)
    rel = os.path.relpath(Path(out).resolve(), Path(hashfile).resolve().parent)
    Path(hashfile).write_text(f"{C.sha_file(out)}  {rel}\n")
    print("p2 retry prompts", len(rows), dict(Counter((r["task"], r["retry_of_kind"]) for r in rows)),
          "budget-stop rows not retried:", n_budget)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "p1" and len(sys.argv) == 4:
        p1(sys.argv[2], sys.argv[3])
    elif cmd == "p2" and len(sys.argv) == 6:
        p2(*sys.argv[2:6])
    else:
        raise SystemExit(__doc__)
