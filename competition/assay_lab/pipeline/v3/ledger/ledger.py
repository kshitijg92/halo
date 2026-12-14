"""V3 unit ledger API. check_episode(ep) returns a list of violations (empty = clean). Fails closed on unknown units.

Episode units are a list of dicts, each {"type": ..., "value": ..., optional "lab": ...}:
  lab         value = key of units.json "labs" (brca_lsp, mc_center3, hms_center1_sciA, jump_moa_stain3, cpjump1, ...)
  cell_line   value = raw line name as in the source, plus "lab"
  cp_barcode  value = plate barcode (every acquisition of a barcode carries the barcode's label)
  compound    value = compound id/name (CP: broad id; label from the CP partition; other families: shared)
  operator    value = v2/kill operator name
  dose        value = number (shared)
"""
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SPLITS = ("train", "ho_open", "ho_sealed")


@lru_cache(maxsize=1)
def load() -> dict:
    u = json.loads((HERE / "units.json").read_text())
    add_dir = HERE / "additions"
    if add_dir.is_dir():
        for f in sorted(add_dir.glob("*.json")):
            a = json.loads(f.read_text())
            for section in ("labs", "cp_barcodes", "brca_lines", "line_aliases"):
                for k, v in a.get(section, {}).items():
                    if k in u[section]:
                        raise ValueError(f"ledger addition {f.name} relabels existing {section}:{k}")
                    if section != "line_aliases" and v not in u["labels"] + ["shared_by_line", "shared_by_plate"]:
                        raise ValueError(f"ledger addition {f.name}: bad label {v}")
                    u[section][k] = v
    part = json.loads((ROOT / u["cp_compound_partition"]["file"]).read_text())
    cmp = {}
    for k in u["cp_compound_partition"]["train_keys"]:
        cmp.update({c: "train" for c in part[k]})
    for k in u["cp_compound_partition"]["eval_keys"]:
        cmp.update({c: "eval_shared" for c in part[k]})
    for c in u["cp_compound_partition"]["banned"]:
        cmp[c] = "banned"
    u["_cp_compounds"] = cmp
    return u


def canon(name: str) -> str:
    """Spelling-insensitive key: uppercase alphanumerics only (HS 578T == HS578T, MDA-MB-231 == MDAMB231)."""
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


def normalise_line(name: str) -> str:
    """Alias map first (MCF10A variants, additions), then the canonical spelling key."""
    return canon(load()["line_aliases"].get(name, name))


def _brca_canon_labels() -> dict:
    u = load()
    if "_brca_canon" not in u:
        m = {}
        for line, lab in u["brca_lines"].items():
            m.setdefault(normalise_line(line), set()).add(lab)
        u["_brca_canon"] = m
    return u["_brca_canon"]


def cp_compound_label(cid: str) -> str:
    """CP compounds: full broad id or 13-char core id."""
    m = load()["_cp_compounds"]
    if cid in m:
        return m[cid]
    core = cid[:13]
    return m.get(core, "unknown")


def label(unit: dict, family: str) -> str:
    u = load()
    t, v = unit.get("type"), unit.get("value")
    if t == "lab":
        return u["labs"].get(v, "unknown")
    if t == "cell_line":
        lab = unit.get("lab")
        if lab == "brca_lsp":
            return u["brca_lines"].get(v, "unknown")
        lab_label = u["labs"].get(lab, "unknown")
        return "shared" if lab_label == "shared_by_plate" else lab_label
    if t == "cp_barcode":
        if v in u["cp_barcodes"]:
            return u["cp_barcodes"][v]
        if any(str(v).startswith(p) for p in u["cp_final_barcode_prefixes"]):
            return "final_existing"
        return "unknown"
    if t == "compound":
        if family == "cp" or unit.get("lab") in ("jump_moa_stain3", "cpjump1") or unit.get("cp"):
            return cp_compound_label(str(v))
        return "shared"
    if t == "operator":
        return u["operators"]["v2"].get(v, "unknown")
    if t == "dose":
        return "shared"
    return "unknown"


def _exception_ok(ep, unit) -> bool:
    for ex in load()["shared_exceptions"]:
        if ex["family"] == ep["family"] and ep["split"] in ex["split"] and unit.get("type") == "cell_line" \
                and str(unit.get("lab", "")).startswith(ex["lab_prefix"]) and normalise_line(unit["value"]) == ex["cell_line"]:
            return True
    return False


def check_episode(ep: dict) -> list:
    """Violations for one episode (list of strings). family in growth|cp|v2|kill; split in train|ho_open|ho_sealed."""
    out = []
    fam, split = ep.get("family"), ep.get("split")
    if split not in SPLITS:
        return [f"bad split {split!r}"]
    units = ep.get("units")
    if not isinstance(units, list) or not units:
        return ["no units listed"]
    u = load()
    trained_norm = {normalise_line(x) for x in u["trained_normalised_lines"]}
    brca_canon = _brca_canon_labels()
    has_lab = False
    for unit in units:
        t = unit.get("type")
        lab = label(unit, fam)
        if t == "lab":
            has_lab = True
        if lab in ("banned", "final_existing", "dev_existing", "unknown"):
            out.append(f"{t}:{unit.get('value')} is {lab}")
            continue
        if t in ("dose",) or lab == "shared":
            continue
        if t == "lab":
            if lab not in (split, "shared_by_line", "shared_by_plate"):
                out.append(f"lab:{unit['value']} is {lab}, episode split {split}")
            continue
        if t == "operator":
            if split == "train" and lab != "train":
                out.append(f"operator:{unit['value']} is {lab} in a train episode")
            continue
        if t == "compound":  # CP partition
            if split == "train" and lab != "train":
                out.append(f"cp compound {unit['value']} is {lab} in a train episode")
            continue
        if t == "cell_line" and unit.get("lab") != "brca_lsp":
            # a line from another lab must not be a BRCA dev line anywhere, nor a BRCA held-out line in training
            labs_here = brca_canon.get(normalise_line(unit["value"]), set())
            if "dev_existing" in labs_here or (split == "train" and labs_here & {"ho_open", "ho_sealed"}):
                out.append(f"cell_line:{unit['value']} ({unit.get('lab')}) collides with BRCA line labelled {sorted(labs_here)}")
                continue
        if t == "cell_line" and split != "train" and normalise_line(unit["value"]) in trained_norm \
                and not _exception_ok(ep, unit):
            out.append(f"cell_line:{unit['value']} normalises to a trained line in a {split} episode")
            continue
        if t == "cell_line" and _exception_ok(ep, unit):
            continue
        if lab != split:
            out.append(f"{t}:{unit.get('value')} is {lab}, episode split {split}")
    if not has_lab:
        out.append("no lab unit listed")
    return out
