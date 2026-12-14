"""V3 strings registry (G5). Every natural-language claim frame / lexicon entry / rule sentence / protocol section
that can enter a prompt is a registry entry. Generators reference entries by id; the gate re-renders and checks.

Entry: {id, text, author, kind, pool, family, claim_type, source_file, note}
  author  one of allowlist.json allowed_authors (agent-code:claude, agent-code:codex, source-metadata, nebius:<model>)
  kind    claim_frame | lexicon | rule | protocol | description
  pool    train | eval | frozen     (frozen = existing frozen env/builder strings, train-usable)
Registry files: strings/registry.jsonl (W0 seed) plus strings/registry.d/<builder>.jsonl (one file per builder)."""
import json
import string
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ("id", "text", "author", "kind", "pool", "family", "claim_type", "source_file")


def load() -> dict:
    files = [HERE / "registry.jsonl"] + sorted((HERE / "registry.d").glob("*.jsonl")) if (HERE / "registry.d").is_dir() \
        else [HERE / "registry.jsonl"]
    reg = {}
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            missing = [k for k in FIELDS if k not in e]
            if missing:
                raise ValueError(f"{f.name}: entry {e.get('id')} missing {missing}")
            if e["id"] in reg:
                raise ValueError(f"duplicate string id {e['id']} in {f.name}")
            reg[e["id"]] = e
    return reg


def allowlist() -> dict:
    return json.loads((HERE / "allowlist.json").read_text())


def slots_of(text: str) -> set:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def render(entry_or_text, slots: dict) -> str:
    text = entry_or_text["text"] if isinstance(entry_or_text, dict) else entry_or_text
    need = slots_of(text)
    missing = need - set(slots)
    if missing:
        raise KeyError(f"missing slots {sorted(missing)}")
    return text.format(**{k: slots[k] for k in need})


def write_entries(builder: str, entries: list) -> Path:
    """Write (replace) strings/registry.d/<builder>.jsonl after checking fields and authors."""
    allowed = set(allowlist()["allowed_authors"])
    for e in entries:
        missing = [k for k in FIELDS if k not in e]
        if missing:
            raise ValueError(f"entry {e.get('id')} missing {missing}")
        if e["author"] not in allowed:
            raise ValueError(f"entry {e['id']}: author {e['author']} not on the allowlist")
        if not e["id"].startswith(builder + ":"):
            raise ValueError(f"entry ids must start with '{builder}:'")
    d = HERE / "registry.d"
    d.mkdir(exist_ok=True)
    p = d / f"{builder}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in entries))
    return p
