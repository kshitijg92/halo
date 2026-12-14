"""Dev sets through the API generator: adapted copy of run_growth / run_cp in submission/halo/competition/assay_lab/run_eval.py
(that file is not modified; its runners are imported unchanged).

  growth challenge : assay_eval.growth_runner.run_layout -> the frozen envs/growth/model_dev.run_batch, strict json.loads parser,
                     growth.py scorer; scored with growth_runner.score_layout. Data: submission/eval_data_dev/growth/dev/challenge.jsonl
                     (+ hidden.jsonl beside it, read by the scorer only).
  CP dev pairs     : assay_eval.cp_runner.run_set -> the run_base episode loop (first JSON object with an "action" key, visible =
                     raw.strip(), assistant history = visible only), frozen envs/cellpainting/env.py scorer; scored with
                     cp_runner.score_set (a pair is strict iff both members are). Data: submission/eval_data_dev/cellpainting/.
The runners render every prompt with tok.apply_chat_template and hand the text to engine.generate. Here tok is apigen.HandleTok (the
"rendered text" is the message list itself) and the engine is apigen.Engine (one API request per prompt). Nothing else changes.
Every data file is checked against submission/eval_data_dev/SHA256SUMS before use. Smoke mode points the same runners at a small
TRAINING data root built from probe400 (smoke.py), with split "train" (growth) / "v3tr" (CP).
"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
COMP = ROOT / "submission/halo/competition/assay_lab"
DEV_DATA = ROOT / "submission/eval_data_dev"
if str(COMP) not in sys.path:
    sys.path.insert(0, str(COMP))
from assay_eval import cp_runner, growth_runner  # noqa: E402  (unchanged; import runs paths.check_envs, the sha256 pins)
from assay_eval.paths import cp_data_files, cp_sets, growth_layouts  # noqa: E402

import apigen  # noqa: E402


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_path(p):
    p = Path(p).resolve()
    assert "final" not in str(p) and "/sealed/" not in str(p), f"refusing a final or sealed path: {p}"
    return p


def verify_dev(files):
    want = {}
    for line in (DEV_DATA / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            want[rel.strip()] = h
    got = {}
    for f in files:
        f = check_path(f)
        rel = str(f.relative_to(DEV_DATA))
        assert want.get(rel) == sha(f), f"{rel} differs from eval_data_dev/SHA256SUMS"
        got[rel] = want[rel]
    return got


def _turn_stats(turns, parse_failed):
    nt = len(turns)
    s = lambda f: sum(t.get(f) or 0 for t in turns)  # noqa: E731
    return {"turns": nt, "prompt_tokens_per_turn": round(s("prompt_tokens") / nt, 1) if nt else None,
            "completion_tokens_per_turn": round(s("new_tokens") / nt, 1) if nt else None,
            "reasoning_chars_per_turn": round(s("reasoning_chars") / nt, 1) if nt else None,
            "usd": s("cost_nd") / 1e9, "usd_new_spend": sum(t.get("cost_nd") or 0 for t in turns if not t.get("cache_hit")) / 1e9,
            "parse_failed_turns": parse_failed,
            "finish_length_turns": sum(t.get("finish_reason") == "length" for t in turns),
            "empty_visible_turns": sum(not (t.get("raw") or "").strip() for t in turns)}


def run_growth_layout(client, path, outdir, label, set_name="growth_dev", expect_n=None):
    path = check_path(path)
    outdir = check_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    glog, t0 = [], time.time()
    tok = apigen.HandleTok()
    engine = apigen.Engine(client, glog, f"{set_name}|{label}")
    rows, gens, state = growth_runner.run_layout(engine, tok, path)
    if expect_n is not None:
        assert len(rows) == expect_n, f"{set_name}: {len(rows)} cases, expected {expect_n}"
    stopped = {g["case_id"] for g in gens if g.get("budget_stop")}
    keep = [r for r in rows if r["case_id"] not in stopped]
    pf = 0
    for g in gens:
        try:
            json.loads(g.get("raw") or "")
        except ValueError:
            pf += 1
    stem = f"{label}__growth_dev__{path.stem}"
    with open(outdir / f"{stem}.jsonl", "w") as f:       # model_dev.run_batch rows, as growth_runner writes growth_<layout>.jsonl
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(outdir / f"{stem}.generations.jsonl", "w") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
    with open(outdir / f"{stem}.gens.jsonl", "w") as f:
        for g in sorted(glog, key=lambda g: (str(g["case_id"]), g["turn"])):
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    n = len(keep)
    summ = {"label": label, "set": set_name, "file": str(path), "file_sha256": sha(path), "n_planned": len(rows), "partial": bool(stopped),
            "excluded_budget_stopped": sorted(stopped), **(growth_runner.score_layout(keep) if keep else {"n": 0}),
            "loop": "assay_eval.growth_runner.run_layout (model_dev.run_batch)", "template_kwargs_seen": sorted(tok.template_kwargs),
            "api": dict(_turn_stats(gens, pf), episodes=n, turns_per_episode=round(len(gens) / max(1, len(rows)), 3), usd_per_episode=round(sum(g.get("cost_nd") or 0 for g in gens) / 1e9 / max(1, len(rows)), 6),
                        completion_tokens_per_episode=round(sum(g.get("new_tokens") or 0 for g in gens) / max(1, len(rows)), 1),
                        cache_hit_turns=sum(bool(g.get("cache_hit")) for g in glog)),
            "model": client.m["id"], "eval_s": round(time.time() - t0, 1), "runner_sha256": sha(__file__), "date": date()}
    (outdir / f"{stem}.summary.json").write_text(json.dumps(summ, indent=1))
    print("PANEL_SET_SUMMARY", json.dumps({k: summ.get(k) for k in ("label", "set", "n", "n_planned", "partial", "strict", "rate")}
                                          | {"usd": summ["api"]["usd"]}), flush=True)
    return summ


def run_cp_set(client, data_root, public, hidden, split, outdir, label, set_name="cp_dev", expect_pairs=None):
    data_root, public, hidden = check_path(data_root), check_path(public), check_path(hidden)
    outdir = check_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    glog, t0 = [], time.time()
    tok = apigen.HandleTok()
    engine = apigen.Engine(client, glog, f"{set_name}|{label}")
    records, state = cp_runner.run_set(engine, tok, data_root, public, hidden, split)
    units = {}
    for r in records:
        units.setdefault(tuple(r["unit"]), []).append(r)
    if expect_pairs is not None:
        assert len(units) == expect_pairs and len(records) == 2 * expect_pairs, f"{set_name}: {len(units)} units / {len(records)} members"
    stopped_units = {u for u, rs in units.items() if any(t.get("budget_stop") for r in rs for t in r["turns"])}
    keep = [r for r in records if tuple(r["unit"]) not in stopped_units]
    turns = [t for r in records for t in r["turns"]]
    stem = f"{label}__{set_name}__{public.stem}"
    with open(outdir / f"{stem}.jsonl", "w") as f:       # cp_runner records, as run_eval writes cellpainting_<set>.jsonl
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(outdir / f"{stem}.gens.jsonl", "w") as f:
        for g in sorted(glog, key=lambda g: (str(g["case_id"]), g["turn"])):
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    summ = {"label": label, "set": set_name, "public": str(public), "public_sha256": sha(public), "hidden_sha256": sha(hidden),
            "n_planned_units": len(units), "partial": bool(stopped_units), "excluded_budget_stopped_units": sorted(map(list, stopped_units)),
            **(cp_runner.score_set(keep) if keep else {"n": 0}),
            "loop": "assay_eval.cp_runner.run_set (run_base episode loop)", "template_kwargs_seen": sorted(tok.template_kwargs),
            "api": dict(_turn_stats(turns, sum(not t.get("parsed") for t in turns)), episodes=len(records),
                        turns_per_episode=round(len(turns) / max(1, len(records)), 3),
                        usd_per_episode=round(sum(t.get("cost_nd") or 0 for t in turns) / 1e9 / max(1, len(records)), 6),
                        completion_tokens_per_episode=round(sum(t.get("new_tokens") or 0 for t in turns) / max(1, len(records)), 1),
                        invalid_turns=sum(bool(t.get("invalid")) for t in turns), cache_hit_turns=sum(bool(g.get("cache_hit")) for g in glog)),
            "model": client.m["id"], "eval_s": round(time.time() - t0, 1), "runner_sha256": sha(__file__), "date": date()}
    (outdir / f"{stem}.summary.json").write_text(json.dumps(summ, indent=1))
    print("PANEL_SET_SUMMARY", json.dumps({k: summ.get(k) for k in ("label", "set", "n", "n_planned_units", "partial", "strict", "rate")}
                                          | {"usd": summ["api"]["usd"]}), flush=True)
    return summ


def dev_growth_path():
    p = growth_layouts(DEV_DATA, "dev")["challenge"]
    verify_dev([p, p.with_name("hidden.jsonl")])
    return p


def dev_cp_paths():
    public, hidden = cp_sets(DEV_DATA, "dev")["pairs"]
    verify_dev([public, hidden, *cp_data_files(DEV_DATA, "dev")])
    return DEV_DATA, public, hidden
