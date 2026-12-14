"""W4b ALMANAC: write assay_lab/v3/ledger/additions/nci_almanac.json (labs + line_aliases only), validated first against
units.json and any other additions with the same rules as ledger.load(), then moved into place with one atomic rename.
Run: python3 -I -B ledger_addition.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import json, os
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
LEDGER = V3 / "ledger"
ADD_DIR = LEDGER / "additions"
TARGET = ADD_DIR / "nci_almanac.json"
WORK = Path(__file__).resolve().parent / "work"

ADDITION = {
    "labs": {
        "nci_almanac:FF": "train",
        "nci_almanac:FG": "train",
        "nci_almanac:1A:open": "ho_open",
        "nci_almanac:1A:sealed": "ho_sealed",
    },
    "line_aliases": {
        # canon() alone gives MDAMB231ATCC, which would let a BRCA-trained line pass as fresh in held-out episodes
        "MDA-MB-231/ATCC": "MDA-MB-231",
    },
}


def validate(add: dict):
    assert set(add) <= {"labs", "cp_barcodes", "brca_lines", "line_aliases"}, set(add)
    u = json.loads((LEDGER / "units.json").read_text())
    others = sorted(p for p in ADD_DIR.glob("*.json") if p.name != TARGET.name) if ADD_DIR.is_dir() else []
    for f in others + [None]:
        a = add if f is None else json.loads(f.read_text())
        for section in ("labs", "cp_barcodes", "brca_lines", "line_aliases"):
            for k, v in a.get(section, {}).items():
                if k in u[section]:
                    raise ValueError(f"{'nci_almanac' if f is None else f.name} relabels existing {section}:{k}")
                if section != "line_aliases" and v not in u["labels"] + ["shared_by_line", "shared_by_plate"]:
                    raise ValueError(f"bad label {v}")
                u[section][k] = v
    return [p.name for p in others]


others = validate(ADDITION)
WORK.mkdir(exist_ok=True)
tmp = WORK / "nci_almanac.json.tmp"
tmp.write_text(json.dumps(ADDITION, indent=1, sort_keys=True) + "\n")
json.loads(tmp.read_text())
ADD_DIR.mkdir(exist_ok=True)
os.replace(tmp, TARGET)
print("validated against units.json + other additions:", others, "->", TARGET)
