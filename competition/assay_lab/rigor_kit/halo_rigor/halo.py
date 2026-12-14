"""Readers for Halo artifacts: recipe YAML, the training log, and HF ``trainer_state.json``.

What this reads, and from where (Halo 1.3.0, competition branch):
- the SFT recipe YAML passed to ``whitehalo launch sft <recipe>`` (keys ``dataset``,
  ``conversation_field``, ``num_train_epochs``, ``per_device_train_batch_size``,
  ``gradient_accumulation_steps``, ``max_length``, ``seed``, ``output_dir``);
- the run log (``<output_dir>/log/run.log``, or captured stdout): the Trainer banner
  (``Num examples``, ``Num Epochs``, ``Total optimization steps``, ``Total train batch size``),
  Halo's ``Filtered out X/Y examples`` line, and the final metrics dict with
  ``num_unmasked_output_tokens_seen`` and ``num_attended_tokens_seen``;
- ``checkpoint-*/trainer_state.json`` (``global_step``, ``max_steps``, ``num_train_epochs``,
  ``total_flos``, ``log_history``).

Nothing here hooks into a running Halo job: it reads what a run leaves behind.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any

from .io import guard, read_json, read_text

# ---------------------------------------------------------------------------
# YAML


def load_yaml(path: str | Path) -> dict:
    text = read_text(path)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:  # pragma: no cover - exercised only without PyYAML
        data = _mini_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: recipe is not a mapping")
    return data


def _scalar(s: str) -> Any:
    s = s.strip()
    if s in ("", "~", "null"):
        return None
    if s in ("true", "false"):
        return s == "true"
    if (s[0] == s[-1]) and s[0] in "'\"":
        return s[1:-1]
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def _mini_yaml(text: str) -> dict:
    """Enough YAML for flat Halo recipes: ``key: scalar`` and ``key:`` followed by ``- item`` lines."""
    out: dict = {}
    key = None
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.lstrip().startswith("- ") and key is not None:
            if not isinstance(out.get(key), list):
                out[key] = []
            out[key].append(_scalar(line.lstrip()[2:]))
            continue
        if not line.startswith(" ") and ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            out[key] = _scalar(v) if v.strip() else None
    return out


def read_recipe(path: str | Path, path_map: list | None = None) -> dict:
    raw = load_yaml(path)
    ds = raw.get("dataset") or []
    if isinstance(ds, str):
        ds = [ds]
    mapped = []
    for d in ds:
        d = str(d)
        for old, new in path_map or []:
            if d.startswith(old):
                d = new + d[len(old):]
        mapped.append(d)
    return {
        "path": str(path),
        "datasets": mapped,
        "datasets_as_written": [str(d) for d in ds],
        "conversation_field": raw.get("conversation_field") or "messages",
        "num_train_epochs": raw.get("num_train_epochs"),
        "per_device_train_batch_size": raw.get("per_device_train_batch_size"),
        "gradient_accumulation_steps": raw.get("gradient_accumulation_steps", 1),
        "max_length": raw.get("max_length"),
        "seed": raw.get("seed"),
        "output_dir": raw.get("output_dir"),
        "max_steps": raw.get("max_steps"),
        "raw": raw,
    }


def expected_updates(n_rows: int, epochs: float, per_device_batch: int, grad_accum: int, world_size: int = 1) -> int:
    """Optimizer updates HF's Trainer takes for n_rows: epochs x ceil(ceil(rows / (batch x world)) / grad_accum)."""
    batches = math.ceil(n_rows / (per_device_batch * world_size))
    return int(epochs * math.ceil(batches / grad_accum))


# ---------------------------------------------------------------------------
# Run log

_INT = r"([0-9][0-9,]*)"
LOG_PATTERNS = {
    "num_examples": re.compile(r"Num examples = " + _INT),
    "num_epochs": re.compile(r"Num Epochs = " + _INT),
    "update_steps_per_epoch": re.compile(r"Num update steps per epoch = " + _INT),
    "total_optimization_steps": re.compile(r"Total optimization steps = " + _INT),
    "total_train_batch_size": re.compile(r"Total train batch size \(w\. parallel, distributed & accumulation\) = " + _INT),
    "gradient_accumulation_steps": re.compile(r"Gradient Accumulation steps = " + _INT),
    "trainable_parameters": re.compile(r"Number of trainable parameters = " + _INT),
}
FILTERED_RE = re.compile(r"Filtered out " + _INT + r"/" + _INT + r" examples")
FINAL_RE = re.compile(r"\{'train_runtime'.*?\}")


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_run_log(path: str | Path) -> dict:
    """Parse a Halo SFT log. If the log holds several trainings (a smoke run, then the real one), the last one wins."""
    text = read_text(path)
    out: dict = {"source": str(path)}
    for key, rx in LOG_PATTERNS.items():
        ms = rx.findall(text)
        if ms:
            out[key] = _int(ms[-1])
            if len(set(ms)) > 1:
                out.setdefault("_multiple", []).append(key)
    filt = FILTERED_RE.findall(text)
    if filt:
        out["filtered_out"] = [[_int(a), _int(b)] for a, b in filt]
    finals = FINAL_RE.findall(text)
    if finals:
        try:
            d = ast.literal_eval(finals[-1])
            for k in ("train_runtime", "train_loss", "num_unmasked_output_tokens_seen", "num_attended_tokens_seen", "epoch"):
                if k in d:
                    out["final_" + k] = float(d[k])
        except (ValueError, SyntaxError):
            pass
    return out


def read_trainer_state(path: str | Path) -> dict:
    d = read_json(path)
    out = {k: d.get(k) for k in ("global_step", "max_steps", "num_train_epochs", "train_batch_size", "total_flos", "epoch")}
    out["source"] = str(path)
    hist = d.get("log_history") or []
    for entry in reversed(hist):
        if "num_unmasked_output_tokens_seen" in entry:
            out["unmasked_tokens_at_step"] = [entry.get("step"), entry["num_unmasked_output_tokens_seen"]]
            break
    return out


# ---------------------------------------------------------------------------
# Training budget from whatever a run left behind

BUDGET_FIELDS = ("optimizer_updates", "epochs", "train_examples", "unmasked_tokens", "attended_tokens", "total_flos", "effective_batch")


def _files_for(src: Path) -> list:
    if src.is_file():
        return [src]
    files = []
    for name in ("trainer_state.json", "train_summary.json", "halo_config.yaml", "recipe.yaml", "run.log"):
        files += sorted(src.rglob(name))
    files += sorted(p for p in src.glob("*.log"))
    return list(dict.fromkeys(files))


def read_run_budget(sources: list) -> dict:
    """Collect the training budget of one run from any mix of: Halo log, trainer_state.json, recipe/halo_config YAML,
    or a directory holding them. Each value records where it came from. The Halo log is preferred."""
    budget: dict = {}
    prov: dict = {}

    def put(key: str, value: Any, src: str, prefer: bool = False) -> None:
        if value is None:
            return
        if key not in budget or prefer:
            budget[key] = value
            prov[key] = src

    for s in sources:
        for f in _files_for(guard(Path(s))):
            name = f.name
            if f.suffix == ".log":
                log = parse_run_log(f)
                put("optimizer_updates", log.get("total_optimization_steps"), f"{f}: Total optimization steps", prefer=True)
                put("epochs", log.get("num_epochs"), f"{f}: Num Epochs", prefer=True)
                put("train_examples", log.get("num_examples"), f"{f}: Num examples", prefer=True)
                put("effective_batch", log.get("total_train_batch_size"), f"{f}: Total train batch size", prefer=True)
                put("unmasked_tokens", log.get("final_num_unmasked_output_tokens_seen"), f"{f}: final num_unmasked_output_tokens_seen", prefer=True)
                put("attended_tokens", log.get("final_num_attended_tokens_seen"), f"{f}: final num_attended_tokens_seen", prefer=True)
                if log.get("filtered_out"):
                    put("filtered_out", log["filtered_out"], f"{f}: Filtered out", prefer=True)
            elif name == "trainer_state.json":
                ts = read_trainer_state(f)
                put("optimizer_updates", ts.get("global_step"), f"{f}: global_step")
                put("epochs", ts.get("num_train_epochs"), f"{f}: num_train_epochs")
                put("total_flos", ts.get("total_flos"), f"{f}: total_flos", prefer=True)
            elif f.suffix in (".yaml", ".yml"):
                rc = read_recipe(f)
                put("epochs", rc.get("num_train_epochs"), f"{f}: num_train_epochs")
                bs, ga = rc.get("per_device_train_batch_size"), rc.get("gradient_accumulation_steps") or 1
                if bs:
                    put("effective_batch", bs * ga, f"{f}: per_device_train_batch_size x gradient_accumulation_steps (one GPU assumed)")
                put("datasets", rc.get("datasets"), f"{f}: dataset")
            elif name == "train_summary.json":
                ts = read_json(f)
                put("optimizer_updates", ts.get("global_step"), f"{f}: global_step")
    budget["_provenance"] = prov
    return budget
