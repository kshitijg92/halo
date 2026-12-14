"""End-to-end dry run of the dev prompt-test pipeline on FAKE generations (no model, no labels). CPU only.
fake gen1 (base: direct/extract/bind; nem: direct/extract; with empty / no-JSON / bad-JSON / schema / missing-experiment /
budget-stop rows) -> build_prompts_dev.py p2 -> fake gen2 -> exec_dev.py -> score_dev.py (primary and pool+ext merge).
Works in methods_dev/dryrun_work/ (deleted at the end); writes DRYRUN_DEV.json (summary only).
Usage: python3 -I -B dryrun_dev.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402
import score_dev as SD  # noqa: E402

W = D.HERE / "dryrun_work"
PY = [sys.executable, "-I", "-B"]
FIELDS_OK = {"exposure_hours": {"value": 72, "quote": "for 72 h"}, "exposure_mode": {"value": "continuous", "quote": ""},
             "readout": {"value": "growth_viability", "quote": "MTT"}, "assay_format": {"value": "2d_culture", "quote": ""},
             "cell_modification": {"value": "parental", "quote": ""}, "data_origin": {"value": "measured_here", "quote": ""},
             "treatment": {"value": "single_free_drug", "quote": ""}}


def fake_reply(task, eid, model, attempt):
    k = int(D.h("dry", task, eid, model, attempt), 16)
    out = k % 3 == 0
    bad = (k >> 8) % 11
    if attempt == 1 and bad == 0:
        return ""
    if attempt == 1 and bad == 1:
        return "I think this is in scope."
    if attempt == 1 and bad == 2:
        return '{"scope": "in_scope", "reason": '
    if task == "scope_direct":
        if attempt == 1 and bad == 3:
            return '{"scope": "maybe"}'
        return json.dumps({"scope": "out_of_scope" if out else "in_scope",
                           "reason": "modified_or_derived_line" if out else "meets_all_rules", "quote": "MTT assay"})
    f = json.loads(json.dumps(FIELDS_OK))
    if out:
        f["cell_modification"] = {"value": "resistant_subline", "quote": "not a verbatim quote xyz"}
    if attempt == 1 and bad == 3:
        f["readout"] = {"value": "MTT", "quote": ""}
    if task == "scope_bind" and bad != 4:
        f = dict({"experiment": {"location": "Table 1", "assay": "MTT", "quote": "MTT"}}, **f)
    return ("<think>short</think>" if model == "base" else "") + json.dumps(f)


def fake_gen(prompts, model, attempt, out, budget_stop_first=False):
    rows = []
    for i, r in enumerate(D.read(prompts)):
        bs = budget_stop_first and i == 0
        vis = "" if bs else fake_reply(r["task"], r["episode_id"], model, attempt)
        if model == "base" and vis.startswith("<think>"):
            vis = vis.split("</think>", 1)[1]
        rows.append({"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": attempt, "visible": vis,
                     "finish": "stop", "think_closed": True, "new_tokens": 10, "prompt_tokens": 100, "budget_stop": bs})
    D.write(out, rows)
    return len(rows)


def run(*a):
    r = subprocess.run(PY + [str(x) for x in a], capture_output=True, text=True, cwd=str(D.HERE))
    if r.returncode != 0:
        raise SystemExit(f"FAILED {a}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    if W.exists():
        shutil.rmtree(W)
    W.mkdir()
    summ = {}
    try:
        for sub in ("dev", "ext"):
            for m in ("base", "nem"):
                p1 = D.HERE / f"prompts_{sub}_{m}_p1.jsonl"
                g1 = W / f"{sub}_{m}_p1__gen.jsonl"
                summ[f"{sub}_{m}_gen1"] = fake_gen(p1, m, 1, g1, budget_stop_first=(m == "nem" and sub == "dev"))
                p2 = W / f"prompts_{sub}_{m}_p2.jsonl"
                run("build_prompts_dev.py", "p2", p1, g1, p2, W / f"DEV_PHASE2_{sub.upper()}_{m.upper()}.sha256")
                g2 = W / f"{sub}_{m}_p2__gen.jsonl"
                summ[f"{sub}_{m}_retries"] = fake_gen(p2, m, 2, g2)
                run("exec_dev.py", m, sub, g1, g2, W / f"preds_{sub}")
                summ[f"{sub}_{m}_exec"] = json.loads((W / f"preds_{sub}" / f"exec_{m}.json").read_text())["preds"]
        run("score_dev.py", "dryrun", W / "preds_dev", W / "SCORE_DRYRUN.json", W / "preds_ext")
        full = json.loads((W / "SCORE_DRYRUN.json").read_text())
        sc = full["primary_dev"]
        sec = full["secondary_pool_plus_ext"]
        assert sec["n_claims"] == 86 and "INCOMPLETE" in sec["decision"]["labels"], sec["decision"]["labels"]
        summ["score_secondary_labels"] = sec["decision"]["labels"]
        summ["score_labels"] = sc["decision"]["labels"]
        summ["score_point"] = sc["decision"]["point"]
        summ["teacher_status"] = sc["teacher_status"]
        summ["incomplete_reasons"] = sc["incomplete_reasons"]
        summ["bind_quote_rates"] = sc["secondary"]["quote_verbatim"]["base_bind"]["experiment"]
        assert any("budget-stop" in x for x in sc["incomplete_reasons"]), "the injected budget-stop row must flag INCOMPLETE"
        p, ex = SD.load_dir(W / "preds_dev")
        p2, ex2 = SD.load_dir(W / "preds_ext")
        e, po = SD.eids_papers(["dev", "ext"])
        both = SD.score_set(SD.merge(p, p2), ex2, e, po, B=200)
        assert both["n_claims"] == len(e) == 86, both["n_claims"]
        summ["merge_pool_plus_ext_n"] = both["n_claims"]
        summ["merge_labels"] = both["decision"]["labels"]
    finally:
        shutil.rmtree(W, ignore_errors=True)
    summ["ran_at_note"] = "fake generations only; dryrun_work/ deleted"
    (D.HERE / "DRYRUN_DEV.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
