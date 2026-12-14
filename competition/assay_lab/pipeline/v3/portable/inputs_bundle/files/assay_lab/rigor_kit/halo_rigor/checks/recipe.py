"""Halo recipe audit: run the leakage checks on the datasets a Halo SFT recipe trains on,
and check the run log against the recipe (rows trained, rows filtered, optimizer updates).

This is the integration point with Halo: it takes the same YAML you pass to
``whitehalo launch sft`` and the log the run writes, before or after training.
"""
from __future__ import annotations

from pathlib import Path

from ..core import Result
from ..halo import expected_updates, parse_run_log, read_recipe
from ..io import is_sealed, read_jsonl
from .leakage import inferability, overlap


def recipe_audit(recipe: str, evals: list | None = None, eval_field: str | None = None, run_log: str | None = None,
                 path_map: list | None = None, world_size: int = 1, ngram: int = 5, threshold: float = 0.8,
                 max_df: float = 0.5) -> list:
    rc = read_recipe(recipe, path_map)
    head = Result("recipe", f"Halo recipe: {Path(recipe).name}")
    head.inputs["recipe"] = str(recipe)
    out = [head]
    rows_all: list = []
    ds_rows = []
    for as_written, d in zip(rc["datasets_as_written"], rc["datasets"]):
        p = Path(d)
        if is_sealed(p):
            head.add("HALO_SEALED_SET_IN_TRAINING", "high", f"the recipe trains on `{as_written}`, which matches the sealed final-set pattern.")
            ds_rows.append([as_written, "sealed: not opened", "-"])
            continue
        if not p.is_file():
            head.add("HALO_DATASET_UNREADABLE", "medium", f"`{as_written}` is not a local file (a Hub dataset or an unmapped container path); pass --path-map to audit it.")
            ds_rows.append([as_written, "not found locally", "-"])
            continue
        rows = read_jsonl(p)
        rows_all.extend(rows)
        ds_rows.append([as_written, str(p) if str(p) != as_written else "(as written)", len(rows)])
        out.append(inferability(rows, rc["conversation_field"], label=p.name))
    head.table("Datasets", ["dataset (recipe)", "read from", "rows"], ds_rows)
    for e in evals or []:
        ep = Path(e).resolve()
        if any(Path(d).resolve() == ep for d in rc["datasets"] if Path(d).exists()):
            head.add("HALO_EVAL_IN_RECIPE", "high", f"the eval file `{e}` is one of the recipe's training datasets.")
        if rows_all:
            out.append(overlap(rows_all, read_jsonl(e), eval_field=eval_field, conversation_field=rc["conversation_field"],
                               ngram=ngram, threshold=threshold, max_df=max_df, label=f"recipe datasets vs {Path(e).name}"))
    n_rows = len(rows_all)
    exp = None
    if n_rows and rc["num_train_epochs"] and rc["per_device_train_batch_size"] and not rc.get("max_steps"):
        exp = expected_updates(n_rows, rc["num_train_epochs"], rc["per_device_train_batch_size"], rc["gradient_accumulation_steps"] or 1, world_size)
    head.metrics = {"datasets": rc["datasets_as_written"], "rows": n_rows, "epochs": rc["num_train_epochs"],
                    "per_device_train_batch_size": rc["per_device_train_batch_size"], "gradient_accumulation_steps": rc["gradient_accumulation_steps"],
                    "world_size_assumed": world_size, "expected_optimizer_updates": exp, "max_length": rc["max_length"], "seed": rc["seed"]}
    if run_log:
        log = parse_run_log(run_log)
        head.inputs["run_log"] = str(run_log)
        head.metrics["log"] = {k: v for k, v in log.items() if k != "source"}
        ne = log.get("num_examples")
        if ne is not None and n_rows and ne < n_rows:
            head.add("HALO_ROWS_DROPPED", "high", f"the recipe's datasets hold {n_rows} rows but the run trained on {ne} (Num examples).", rows=n_rows, trained=ne)
        for x, y in log.get("filtered_out", []):
            if x:
                head.add("HALO_FILTERED_ROWS", "medium", f"Halo filtered out {x}/{y} rows during tokenisation (for example rows over max_length).")
        steps = log.get("total_optimization_steps")
        if exp is not None and steps is not None and steps != exp:
            head.add("HALO_UPDATES_MISMATCH", "medium",
                     f"the log reports {steps} optimizer updates; {n_rows} rows, {rc['num_train_epochs']} epochs and an effective batch of "
                     f"{rc['per_device_train_batch_size'] * (rc['gradient_accumulation_steps'] or 1) * world_size} give {exp}.", logged=steps, expected=exp)
        if "_multiple" in log:
            head.notes.append(f"The log holds more than one training banner ({', '.join(log['_multiple'])}); the last one was used.")
    head.notes.append("Expected updates use HF Trainer arithmetic: epochs x ceil(ceil(rows / (batch x world)) / grad_accum).")
    return out
