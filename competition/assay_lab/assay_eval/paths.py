"""Locations of the frozen environments, their pinned hashes, and the eval-data layout.

The environment files are copied unchanged from the project where they were frozen; any edit fails the run here,
so a score always comes from the scorer that the published results used.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENVS = HERE.parent / "envs"
GROWTH_DIR = ENVS / "growth"
CP_DIR = ENVS / "cellpainting"

# sha256 of the frozen files (see ../README.md, "Provenance").
PINNED = {
    GROWTH_DIR / "growth.py": "1ab33e1ea8bb504f1bdf8c916fea2924f05e7526d6d425b648318980fc8b2235",
    GROWTH_DIR / "model_dev.py": "29fbb86dc846860c30ce7ba667d204ceb1286c3706a7e91550d49215074e7278",
    GROWTH_DIR / "chat.jinja": "ff1dfe032d83b7d60d8cd1c57845c29146134e79ec76cda22b502b04593bd553",
    CP_DIR / "env.py": "510dc8cee1a15976e62ba3ac0e176c7267c090880041f0edf36a31e2aa092c13",
    CP_DIR / "menu.py": "15784624c2223376328f80dde8fdbea16967b65e5d1841f65c30dbbb35982a0d",
}

# Qwen3-8B (revision b968826d9c46dd6066d109eabc6255188de91218): sha256 of tokenizer.chat_template. Cell Painting renders
# with this template (enable_thinking=False); growth renders with envs/growth/chat.jinja.
QWEN3_TEMPLATE_SHA = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
BASE_MODEL = "Qwen/Qwen3-8B"
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_envs() -> None:
    bad = [f"{p.relative_to(ENVS.parent)}: {sha256(p)[:12]} != {want[:12]}" for p, want in PINNED.items() if sha256(p) != want]
    if bad:
        raise SystemExit("frozen environment files changed: " + "; ".join(bad))
    for d in (GROWTH_DIR, CP_DIR):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))


def growth_layouts(root: Path, split: str) -> dict:
    """layout name -> public case file (its scorer keys sit beside it as hidden.jsonl). Paraphrase exists on dev only."""
    return {"challenge": root / "growth" / split / "challenge.jsonl",
            "regular": root / "growth" / split / "regular.jsonl",
            "paraphrase": root / "growth" / f"{split}_paraphrase" / "paraphrase.jsonl"}


def cp_sets(root: Path, split: str) -> dict:
    """set name -> (public cases, hidden keys). 'pairs' = matched pairs; 'paraphrase_units' = pair x paraphrase style (dev only)."""
    c = root / "cellpainting" / "cases"
    return {"pairs": (c / f"{split}_public.jsonl", c / f"{split}_hidden.jsonl"),
            "paraphrase_units": (c / f"{split}_para_public.jsonl", c / f"{split}_para_hidden.jsonl")}


def cp_data_files(root: Path, split: str) -> list:
    d = root / "cellpainting" / "data"
    return [d / f"items_{split}.jsonl", d / f"outputs_{split}.json"]


def data_patterns(split: str) -> list:
    """Hub download patterns for one split of the eval dataset (nothing of another split is fetched)."""
    return [f"growth/{split}/*", f"growth/{split}_paraphrase/*", f"cellpainting/cases/{split}_*",
            f"cellpainting/data/items_{split}.jsonl", f"cellpainting/data/outputs_{split}.json", "SHA256SUMS"]
