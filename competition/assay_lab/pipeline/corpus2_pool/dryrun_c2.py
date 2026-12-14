"""End-to-end dry run of the corpus-2 run stages on FAKE generations (no model, no labels). CPU only.
Usage: python3 -I -B dryrun_c2.py WORKDIR
Copies WORKDIR's inputs / prompts into WORKDIR/dryrun_work/ (marked TEST_ONLY, deleted at the end), then:
 fake Nemotron attempt 1 (../methods_dev/dryrun_dev.fake_gen, imported unchanged: empty / no-JSON / bad-JSON / schema replies, and
 one budget-stop row) -> build_prompts2.py p2 -> fake attempt 2 -> the same for the base val arm -> `run_corpus.sh exec` and
 `run_corpus.sh teacher_labels` on the dry-run dir (HASHLOG redirected to the dry-run dir) -> checks on teacher_labels.jsonl and
 TEACHER_REPORT.json. Writes WORKDIR/DRYRUN_C2.json (summary only)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

sys.path.insert(0, str(C2.MD))
import dryrun_dev as DR  # noqa: E402  (unchanged: fake_gen / fake_reply)

PY = [sys.executable, "-I", "-B"]
COPY = ("inputs_all.jsonl", "inputs_val.jsonl", "prompts_nem_p1.jsonl", "prompts_base_val_p1.jsonl", "selection.jsonl",
        "spec_val_base_p1.json", "spec_val_base_p2.json")


def run(cmd, env=None):
    r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, cwd=str(C2.H), env=env)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def main(work):
    w = C2.guard_path(work).resolve()
    d = w / "dryrun_work"
    if d.exists():
        shutil.rmtree(d)
    (d / "fetched_nem").mkdir(parents=True)
    (d / "fetched_base").mkdir()
    summ = {}
    try:
        for f in COPY:
            shutil.copy(w / f, d / f)
        (d / "TEST_ONLY").write_text("dry run\n")
        nem1, nem2 = C2.nem_labels(d)
        for model, label1, label2, p1, p2, hf, sub in (
                ("nem", nem1, nem2, "prompts_nem_p1.jsonl", "prompts_nem_p2.jsonl", "PHASE2_NEM.sha256", "fetched_nem"),
                ("base", C2.LABEL_BASE_P1, C2.LABEL_BASE_P2, "prompts_base_val_p1.jsonl", "prompts_base_val_p2.jsonl", "PHASE2_BASE.sha256",
                 "fetched_base")):
            g1 = d / sub / f"{label1}__gen.jsonl"
            summ[f"{model}_gen1_rows"] = DR.fake_gen(d / p1, model, 1, g1, budget_stop_first=(model == "nem"))
            (d / sub / f"{label1}__gen.done").write_text("ok\n")
            run(PY + [C2.H / "build_prompts2.py", "p2", d / p1, g1, d / p2, d / hf])
            summ[f"{model}_retry_records"] = len(C2.read(d / p2))
            if summ[f"{model}_retry_records"]:
                summ[f"{model}_gen2_rows"] = DR.fake_gen(d / p2, model, 2, d / sub / f"{label2}__gen.jsonl")
        env = dict(os.environ, WORK=str(d), HASHLOG=str(d / "HASHLOG_dryrun.txt"))
        run(["bash", C2.H / "run_corpus.sh", "exec"], env=env)
        run(["bash", C2.H / "run_corpus.sh", "teacher_labels"], env=env)
        inp = C2.read(d / "inputs_all.jsonl")
        val = C2.read(d / "inputs_val.jsonl")
        tl = C2.read(d / "teacher_labels.jsonl")
        rep = json.loads((d / "TEACHER_REPORT.json").read_text())
        ex = json.loads((d / "preds_nem" / "exec_nem.json").read_text())
        # checks
        assert len(tl) == len(inp) == rep["all"]["n"]
        assert sum(rep["all"]["agreement"].values()) == len(inp)
        assert rep["by_split"]["val"]["n"] == len(val) and rep["by_split"]["train"]["n"] == len(inp) - len(val)
        for r in tl:
            assert r["generated_with"]
            assert (r["teacher_label"] is not None) == (r["agreement"] == "agree")
            if r["agreement"] == "agree":
                assert r["teacher_label"] == r["direct"]["pred"] == r["extract"]["pred"]
            if r["agreement"] == "missing":
                assert "invalid" in (r["direct"]["pred"], r["extract"]["pred"])
        if inp:
            assert ex["budget_stop_rows"] == 1 and ex["budget_stop_unresolved"] == 1, ex
            assert rep["all"]["agreement"].get("missing", 0) >= 1
        has_lab_val = any(r["teacher_label"] for r in tl if r["split"] == "val")
        assert "base_val_vs_teacher" in rep, "the base val section must exist when base predictions exist"
        if has_lab_val:
            assert rep["base_val_vs_teacher"]["labelled_val_claims"] == sum(bool(r["teacher_label"]) for r in tl if r["split"] == "val")
        summ.update(n_claims=len(inp), n_val=len(val), agreement=rep["all"]["agreement"],
                    agreement_rate=rep["all"]["agreement_rate"], label_mix=rep["all"]["label_mix"],
                    verbatim=rep["all"]["verbatim"], exec_nem_counts=ex["counts"],
                    base_val=({a: {k: v[k] for k in ("n", "f1", "invalid")} for a, v in rep["base_val_vs_teacher"]["arms"].items()}
                              if "base_val_vs_teacher" in rep else None),
                    note="fake generations only (methods_dev/dryrun_dev.fake_gen); dryrun_work/ deleted; checks passed")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    C2.write_json(w / "DRYRUN_C2.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
