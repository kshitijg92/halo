"""Result and Finding types shared by every check, with JSON and markdown rendering."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from . import BRAND, __version__

SEVERITIES = ("high", "medium", "low", "info")

# Exit codes for the CLI: a FLAG makes the process fail so a CI job or a
# launcher script can gate on it.
EXIT_OK = 0
EXIT_FLAG = 1
EXIT_ERROR = 2


@dataclass
class Finding:
    """One thing a check noticed. ``code`` is stable and meant for tests and CI rules."""

    code: str
    severity: str
    message: str
    evidence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity {self.severity!r}")

    def to_json(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message, "evidence": self.evidence}


@dataclass
class Table:
    caption: str
    headers: list
    rows: list


@dataclass
class Result:
    check: str
    title: str
    metrics: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    skipped: bool = False

    # ---- status -------------------------------------------------------------
    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        sev = {f.severity for f in self.findings}
        if sev & {"high", "medium"}:
            return "FLAG"
        if "low" in sev:
            return "WARN"
        return "PASS"

    def codes(self) -> list:
        return [f.code for f in self.findings]

    def has(self, code: str) -> bool:
        return any(f.code == code for f in self.findings)

    def get(self, code: str) -> list:
        return [f for f in self.findings if f.code == code]

    def add(self, code: str, severity: str, message: str, **evidence: Any) -> Finding:
        f = Finding(code, severity, message, evidence)
        self.findings.append(f)
        return f

    def table(self, caption: str, headers: list, rows: list) -> None:
        self.tables.append(Table(caption, list(headers), [list(r) for r in rows]))

    # ---- rendering ----------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "tool": BRAND,
            "version": __version__,
            "check": self.check,
            "title": self.title,
            "status": self.status,
            "findings": [f.to_json() for f in self.findings],
            "metrics": self.metrics,
            "inputs": self.inputs,
            "notes": self.notes,
            "tables": [{"caption": t.caption, "headers": t.headers, "rows": t.rows} for t in self.tables],
        }

    def to_markdown(self, level: int = 3) -> str:
        h = "#" * level
        out = [f"{h} {self.title}: **{self.status}**", ""]
        out.append(f"Check `{self.check}` ({BRAND} {__version__}).")
        out.append("")
        if self.inputs:
            out.append("Inputs:")
            for k, v in self.inputs.items():
                out.append(f"- {k}: `{v}`")
            out.append("")
        if self.findings:
            out.append("Findings:")
            for f in sorted(self.findings, key=lambda f: SEVERITIES.index(f.severity)):
                out.append(f"- **{f.severity.upper()}** `{f.code}`: {f.message}")
            out.append("")
        else:
            out.append("Findings: none.")
            out.append("")
        for t in self.tables:
            out.append(f"*{t.caption}*")
            out.append("")
            out.append(md_table(t.headers, t.rows))
            out.append("")
        if self.notes:
            out.append("Notes:")
            for n in self.notes:
                out.append(f"- {n}")
            out.append("")
        return "\n".join(out).rstrip() + "\n"


def md_cell(v: Any) -> str:
    if isinstance(v, float):
        s = f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.3g}"
    else:
        s = str(v)
    return s.replace("|", "\\|").replace("\n", " ")


def md_table(headers: list, rows: list) -> str:
    lines = ["| " + " | ".join(md_cell(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        lines.append("| " + " | ".join(md_cell(c) for c in r) + " |")
    return "\n".join(lines)


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=1, sort_keys=False, default=str)
