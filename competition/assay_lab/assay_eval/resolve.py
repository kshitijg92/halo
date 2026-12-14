"""Resolve the model, adapter and eval data to local directories: a local path is used as is, anything else is a public
Hugging Face repo fetched without a token. A ``--model`` that holds ``adapter_config.json`` is an adapter on the base.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from .paths import BASE_MODEL, BASE_REVISION, cp_data_files, cp_sets, data_patterns, growth_layouts

MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "merges.txt", "vocab.json"]
# A served model needs no local weights: the config and tokenizer files, plus an adapter's own weights for its sha256.
NO_WEIGHTS_FILES = [f for f in MODEL_FILES if f != "*.safetensors"] + ["adapter_model.safetensors"]


def _fetch(ref: str, revision: str | None, repo_type: str = "model", patterns: list | None = None) -> Path:
    p = Path(ref).expanduser()
    if p.exists():
        return p.resolve()
    return Path(snapshot_download(repo_id=ref, revision=revision, repo_type=repo_type, allow_patterns=patterns, token=False))


def resolve_model(model: str, model_revision: str | None, adapter: str | None, adapter_revision: str | None,
                  base_model: str, base_revision: str | None, fetch_weights: bool = True) -> dict:
    """-> {"weights": dir of the full weights, "adapter": dir or None, "tokenizer": dir, "info": {...}}.

    The tokenizer and chat template always come from the base model, so every model is rendered with the same prompts.
    With fetch_weights=False (a served model) a Hub download skips the base weights, so "weights" may hold none."""
    files = MODEL_FILES if fetch_weights else NO_WEIGHTS_FILES
    if model == BASE_MODEL and model_revision is None:
        model_revision = BASE_REVISION
    if base_model == BASE_MODEL and base_revision is None:
        base_revision = BASE_REVISION
    mdir = _fetch(model, model_revision, patterns=files)
    info = {"model": model, "model_revision": model_revision, "base_model": base_model, "base_revision": base_revision}
    if (mdir / "adapter_config.json").is_file():
        if adapter:
            raise SystemExit("--model is already a LoRA adapter (it holds adapter_config.json); drop --adapter")
        adapter_dir = mdir
        info["adapter"] = model
    elif adapter:
        adapter_dir = _fetch(adapter, adapter_revision, patterns=MODEL_FILES)
        info["adapter"] = adapter
    else:
        adapter_dir = None
    if adapter_dir is not None:
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        info["adapter_config"] = {k: cfg.get(k) for k in ("peft_type", "r", "lora_alpha", "target_modules", "base_model_name_or_path")}
        info["adapter_sha256"] = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        weights = tokenizer = _fetch(base_model, base_revision, patterns=files)
    else:
        weights = mdir
        tokenizer = mdir if model == base_model else _fetch(base_model, base_revision, patterns=files)
    return {"weights": weights, "adapter": adapter_dir, "tokenizer": tokenizer, "info": info}


def resolve_data(data: str, revision: str | None, split: str) -> Path:
    """Local directory or Hub dataset id; only the requested split's files are fetched."""
    return _fetch(data, revision, repo_type="dataset", patterns=data_patterns(split))


OPTIONAL = {"paraphrase", "paraphrase_units"}  # development diagnostics; the final split has neither


# Exact SHA256SUMS for the final split, including its dev entries.
FINAL_MANIFEST_SHA256 = "991227241fef593081055bc4d6637f33a15798d6ccb0dd2ff999e4aececf9549"


def verify_data(root: Path, split: str, families: list) -> dict:
    """Check selected inputs against SHA256SUMS. Only dev may omit the manifest.

    Returns {relative path: sha256} of the files the run reads."""
    files = []
    if "growth" in families:
        for name, p in growth_layouts(root, split).items():
            if name not in OPTIONAL or p.is_file():
                files += [p, p.with_name("hidden.jsonl")]
    if "cellpainting" in families:
        for name, pair in cp_sets(root, split).items():
            if name not in OPTIONAL or pair[0].is_file():
                files += list(pair)
        files += cp_data_files(root, split)
    seen = {}
    for p in dict.fromkeys(files):
        if not p.is_file():
            raise SystemExit(f"eval data is missing {p.relative_to(root)} for split {split!r}")
        seen[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        if split == "final":
            raise SystemExit("final evaluation requires SHA256SUMS")
    else:
        manifest = sums.read_bytes()
        if split == "final" and hashlib.sha256(manifest).hexdigest() != FINAL_MANIFEST_SHA256:
            raise SystemExit("SHA256SUMS differs from the pinned final manifest")
        want = {}
        for line in manifest.decode("utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                want[name.strip().lstrip("*")] = digest
        bad = [k for k, v in seen.items() if want.get(k) != v]
        if bad:
            raise SystemExit(f"eval data differs from SHA256SUMS: {bad}")
    return seen
