"""File access with a sealed-set guard, JSON/JSONL readers, hashing and dotted-path lookup.

The sealed-set guard refuses to open any path that looks like a held-out final
set (``final_*``, ``*_final.*``, ``.../final/...``). A rigor tool that reads
the test set by accident would commit the very error it exists to catch.
Override with ``HALO_RIGOR_SEALED_REGEX`` (a regex) or switch the guard off
with ``HALO_RIGOR_ALLOW_SEALED=1`` for the single locked final run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

DEFAULT_SEALED_REGEX = r"(^|[/_.\-])final([/_.\-]|$)"


class SealedPathError(PermissionError):
    pass


def sealed_regex() -> re.Pattern | None:
    if os.environ.get("HALO_RIGOR_ALLOW_SEALED") == "1":
        return None
    return re.compile(os.environ.get("HALO_RIGOR_SEALED_REGEX", DEFAULT_SEALED_REGEX))


def is_sealed(path: str | os.PathLike) -> bool:
    rx = sealed_regex()
    return bool(rx and rx.search(str(Path(path).absolute())))


def guard(path: str | os.PathLike) -> Path:
    p = Path(path)
    if is_sealed(p):
        raise SealedPathError(
            f"refusing to open sealed path {p} (matches the final-set pattern). "
            "Set HALO_RIGOR_ALLOW_SEALED=1 only for the single locked final run."
        )
    return p


def read_text(path: str | os.PathLike) -> str:
    return guard(path).read_text(encoding="utf-8")


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(read_text(path))


def read_jsonl(path: str | os.PathLike) -> list:
    rows = []
    with guard(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i + 1}: not JSON ({e})") from None
    return rows


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with guard(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(paths: Iterable[str | os.PathLike], skipped: list | None = None) -> Iterator[Path]:
    """Yield files under the given paths (directories walked in sorted order). Sealed paths are skipped, not read."""
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for f in sorted(files):
                    fp = Path(root) / f
                    if is_sealed(fp):
                        if skipped is not None:
                            skipped.append(str(fp))
                        continue
                    yield fp
        elif p.exists():
            if is_sealed(p):
                if skipped is not None:
                    skipped.append(str(p))
                continue
            yield p
        else:
            raise FileNotFoundError(p)


_MISSING = object()


def get_path(obj: Any, path: str | None, default: Any = _MISSING) -> Any:
    """Look up a dotted path such as ``score.strict`` or ``messages.-1.content``."""
    if path is None or path == "":
        return obj
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
                continue
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
                continue
            except (ValueError, IndexError):
                pass
        if default is _MISSING:
            raise KeyError(f"path {path!r}: no {part!r}")
        return default
    return cur


def short(sha: str, n: int = 12) -> str:
    return sha[:n]


def describe_input(path: str | os.PathLike) -> str:
    p = Path(path)
    if p.is_file():
        return f"{p} (sha256 {short(sha256_file(p))})"
    return str(p)
