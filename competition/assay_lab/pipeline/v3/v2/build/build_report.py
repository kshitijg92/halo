"""Write v2/BUILD_REPORT.json from the written episode files: validator, ledger, frozen-engine strict replay (via the shared episode loop),
independent verdict re-derivation, registry re-render, string provenance, axis counts, action/plan histograms, lengths, shortcut checks.
Usage: python3 -I -B v2/build/build_report.py   (expects v2/train.jsonl, v2/ho_open.jsonl, v2/build/*.json side outputs)"""
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, str(V3 / "v2/code"))
sys.path.insert(0, str(V3 / "strings"))
import importlib.util  # noqa: E402

import grammar as G  # noqa: E402
import registry as REG  # noqa: E402
from cases import run_episode  # noqa: E402

spec = importlib.util.spec_from_file_location("v3_ledger", V3 / "ledger/ledger.py")
LEDGER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LEDGER)
B = V3 / "v2/build"


def hist(xs, edges):
    out = {}
    for x in xs:
        k = next((f"<={e}" for e in edges if x <= e), f">{edges[-1]}")
        out[k] = out.get(k, 0) + 1
    return {k: out.get(k, 0) for k in [f"<={e}" for e in edges] + [f">{edges[-1]}"]}


def walk(node, out):
    out.append(node)
    for p in node.get("parts", []):
        walk(p, out)


def check_render(e, reg):
    top = e["claim_render"]
    if REG.render(reg[top["string_id"]], top["slots"]) != e["public"]["claim"]:
        return "top render differs"
    nodes = []
    walk(top, nodes)
    for n in nodes:
        parts = n.get("parts", [])
        if n["string_id"].endswith(":WRAP"):
            pt = REG.render(reg[parts[0]["string_id"]], parts[0]["slots"])
            if pt[:1].upper() + pt[1:] != n["slots"]["c"]:
                return "wrap slot differs from its part"
        else:
            for p, key in zip(parts, ("c1", "c2")):
                if REG.render(reg[p["string_id"]], p["slots"]) != n["slots"][key]:
                    return f"part render differs under {n['string_id']}"
    return None


def actions_of(e):
    out = []
    for a in e["trajectory"][:-1]:
        out.append(a["target"] if a["action"] == "inspect" else a["name"])
    return out


def file_stats(path, reg, allowed):
    eps = [json.loads(l) for l in open(path)]
    n = len(eps)
    t0 = time.time()
    val = subprocess.run([sys.executable, "-I", "-B", str(V3 / "contract/validate.py"), str(path)], capture_output=True, text=True)
    validate = json.loads(val.stdout.strip().splitlines()[-1])
    led = [(e["episode_id"], LEDGER.check_episode(e)) for e in eps]
    led_bad = [x for x in led if x[1]]
    strict, invalid_turns, tok_rows = 0, 0, []
    for e in eps:
        traj = e["trajectory"]
        rec = run_episode(e["public"], lambda msgs, k, t=traj: json.dumps(t[k], ensure_ascii=False), e["hidden"])
        strict += rec["score"]["strict"]
        invalid_turns += sum(t["invalid"] for t in rec["turns"])
        # every decision row = first prompt + all earlier (action, observation) pairs + this row's assistant target; the last row is the largest
        chars = len(e["public"]["prompt"])
        for t in rec["turns"]:
            chars += len(t["visible"])
            tok_rows.append(chars / 3.5)
            chars += len(t["observation"] or "")
    vi = subprocess.run([sys.executable, "-I", "-B", str(V3 / "v2/code/verify_independent.py"), str(path)], capture_output=True, text=True)
    vi_out = json.loads((V3 / "v2/out" / f"verify_independent_{Path(path).stem}.json").read_text())
    render_bad = [(e["episode_id"], m) for e in eps for m in [check_render(e, reg)] if m]
    strings_missing = sorted({s for e in eps for s in e["strings"] if s in reg} ^ {s for e in eps for s in e["strings"]})
    authors = sorted({reg[s]["author"] for e in eps for s in e["strings"] if s in reg})
    pools_by_split = Counter(reg[s]["pool"] for e in eps for s in e["strings"] if s in reg)
    acts = [actions_of(e) for e in eps]
    share = lambda f: round(sum(1 for a in acts if f(a)) / n, 4)  # noqa: E731
    per_ct = defaultdict(Counter)
    for e in eps:
        per_ct[e["axes"]["claim_type"]][e["axes"]["verdict"]] += 1
    vh = defaultdict(lambda: defaultdict(Counter))
    for e in eps:
        vh[e["axes"]["cell"]][e["axes"]["claim_type"]][e["axes"]["verdict"]] += 1
    return {
        "file": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "episodes": n,
        "validate": validate, "ledger_violations": len(led_bad), "ledger_examples": led_bad[:3],
        "oracle_strict": {"strict": strict, "n": n, "rate": round(strict / n, 4), "invalid_turns": invalid_turns,
                          "how": "trajectory replayed through cases.run_episode -> frozen engine Env.step + score_trajectory"},
        "verify_independent": {"mismatches": len(vi_out["mismatches"]), "n": vi_out["n"], "closest_tolerance_units": vi_out["min_distance_in_tolerance_units"][:3],
                               "returncode": vi.returncode},
        "registry_render": {"bad": len(render_bad), "examples": render_bad[:3]},
        "strings": {"ids_not_in_registry": strings_missing, "authors": authors, "authors_allowlisted": set(authors) <= allowed,
                    "pool_uses": dict(pools_by_split)},
        "verdict_mix": dict(sorted(Counter(e["axes"]["verdict"] for e in eps).items())),
        "verdict_share": {k: round(v / n, 4) for k, v in sorted(Counter(e["axes"]["verdict"] for e in eps).items())},
        "per_claim_type": {k: {"n": sum(v.values()), **dict(sorted(v.items()))} for k, v in sorted(per_ct.items())},
        "per_cell_claim_type_verdict": {c: {k: dict(sorted(v.items())) for k, v in sorted(d.items())} for c, d in sorted(vh.items())},
        "per_cell": dict(sorted(Counter(e["axes"]["cell"] for e in eps).items())),
        "per_source": dict(sorted(Counter(e["axes"]["source"] for e in eps).items())),
        "per_operator_episodes_containing": dict(sorted(Counter(o for e in eps for o in set(e["hidden"]["ops"])).items())),
        "schema_id": dict(sorted(Counter(e["axes"]["schema_id"] for e in eps).items())),
        "heldout_schema_share_by_cell": {c: round(sum(1 for e in eps if e["axes"]["cell"] == c and e["axes"]["heldout_schema"]) /
                                                  max(1, sum(1 for e in eps if e["axes"]["cell"] == c)), 3) for c in sorted({e["axes"]["cell"] for e in eps})},
        "column_order_class": dict(Counter(e["axes"]["column_order_class"] for e in eps)),
        "distinct_column_orders": len({(e["axes"]["schema_id"], tuple(e["axes"]["column_order"])) for e in eps}),
        "wording_pool": dict(Counter(e["axes"]["wording_pool"] for e in eps)),
        "frames_used": len({s for e in eps for s in e["strings"] if ":frozen:" in s or ":train:" in s}),
        "action_episode_share": {"inspect_any": share(lambda a: "schema" in a or "rows" in a), "inspect_schema": share(lambda a: "schema" in a),
                                 "rows": share(lambda a: "rows" in a), "groupby": share(lambda a: "groupby" in a),
                                 "summarize": share(lambda a: "summarize" in a), "compare": share(lambda a: "compare" in a),
                                 "multi_summarize": share(lambda a: a.count("summarize") >= 2)},
        "action_counts_in_targets": dict(sorted(Counter(x for a in acts for x in a).items())),
        "n_actions_hist": dict(sorted(Counter(len(a) for a in acts).items())),
        "plan_shape_top": Counter(e["axes"]["plan_shape"] for e in eps).most_common(25),
        "plan_shape_distinct": len({e["axes"]["plan_shape"] for e in eps}),
        "n_rows_hist": hist([e["axes"]["n_rows"] for e in eps], [25, 50, 100, 150, 200, 300]),
        "n_rows_minmax": [min(e["axes"]["n_rows"] for e in eps), max(e["axes"]["n_rows"] for e in eps)],
        "est_tokens_max_row_hist": hist([e["axes"]["est_tokens_max_row"] for e in eps], [1500, 1800, 2100, 2400, 2600, 2800]),
        "est_tokens_max_row_max": max(e["axes"]["est_tokens_max_row"] for e in eps),
        "decision_rows": sum(len(a) + 1 for a in acts),
        "verdict_rows_over_decision_rows": round(n / sum(len(a) + 1 for a in acts), 4),
        "exact_tokens_row": {"how": "gen.py length gate: W8a envs/v2_adapter.sft_rows (multiturn chat.jinja row, all observations) tokenised by "
                                    "train/tokens.Halo (pinned Qwen3 tokenizer); cap 3,000",
                             "max": max(e["axes"]["exact_tokens_row"] for e in eps),
                             "p95": sorted(e["axes"]["exact_tokens_row"] for e in eps)[int(0.95 * (n - 1))],
                             "over_3000": sum(1 for e in eps if e["axes"]["exact_tokens_row"] > 3000)},
        "tokens_recomputed": {"how": "chars/3.5 of the replayed conversation (first prompt + history + the row's assistant target), every decision row",
                              "rows": len(tok_rows), "max": round(max(tok_rows), 1), "over_2800": sum(1 for x in tok_rows if x > 2800)},
        "nulls_episodes": sum(1 for e in eps if e["axes"]["nulls"]),
        "seconds_checks": round(time.time() - t0, 1),
    }


def main():
    reg = REG.load()
    allowed = set(REG.allowlist()["allowed_authors"])
    rep = {"family": "v2", "builder": "W4", "written": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "engine": {"frozen": "assay_lab/v2/code/engine.py", "sha256": hashlib.sha256((V3 / "v2/code/engine.py").read_bytes()).hexdigest(),
                      "copy_identical": hashlib.sha256((V3 / "v2/code/engine.py").read_bytes()).hexdigest() ==
                      hashlib.sha256((V3.parent / "v2/code/engine.py").read_bytes()).hexdigest(),
                      "prompt_copy_identical": (V3 / "v2/code/prompt.py").read_bytes() == (V3.parent / "v2/code/prompt.py").read_bytes()},
           "files": {}}
    for name in ("train", "ho_open"):
        rep["files"][name] = file_stats(V3 / f"v2/{name}.jsonl", reg, allowed)
    for side in ("run_log", "sealed_dryrun", "determinism", "hidden_field_summary", "param_crosstab", "protected_overlap", "gate_v2", "w8a_tokens",
                 "canon_summary", "notes"):
        p = B / f"{side}.json"
        if p.exists():
            rep[side] = json.loads(p.read_text())
    (V3 / "v2/BUILD_REPORT.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n")
    t = rep["files"]["train"]
    print(json.dumps({k: rep["files"][k]["validate"] for k in rep["files"]}), json.dumps({k: rep["files"][k]["oracle_strict"]["rate"] for k in rep["files"]}),
          json.dumps(t["action_episode_share"]))


if __name__ == "__main__":
    main()
