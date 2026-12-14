"""W0: write ledger/units.json, the single assignment of every V3 data unit to one label.
Inputs: overnight_assay/protocol.json (BRCA line split), cellpainting/code/sources.py barcodes (transcribed),
cellpainting/data/compound_partition.json. Deterministic; rerun gives identical bytes."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guard  # noqa: E402

guard.install()
ROOT = Path(guard.ROOT)
OUT = Path(__file__).resolve().parent / "units.json"

lines = json.loads((ROOT / "overnight_assay/protocol.json").read_text())["lines"]
brca = {}
test_ho = sorted((l for l, s in lines.items() if s == "test" and l != "MCF10A"),
                 key=lambda l: hashlib.sha256(("v3-ghl/" + l).encode()).hexdigest())
for line, split in sorted(lines.items()):
    if split == "train":
        brca[line] = "train"
    elif split == "dev":
        brca[line] = "dev_existing"
    elif line == "MCF10A":
        brca[line] = "banned"  # normalises to a trained line (MCF10A (GM)); dropped from GH-L
    else:
        brca[line] = "ho_open" if test_ho.index(line) < 6 else "ho_sealed"

cp_train = ["BR00115125", "BR00115126", "BR00115127", "BR00115128", "BR00115129", "BR00115130", "BR00115131",
            "BR00115134", "BR00117008", "BR00117009", "BR00117054", "BR00117055"]
cp_dev = ["BR00112197", "BR00112198", "BR00112201", "BR00112202", "BR00112204", "BR00113818", "BR00113821",
          "BR00117015", "BR00117016", "BR00117017", "BR00117019", "BR00117020", "BR00117021"]
cp_final = (["BR00116620", "BR00116621", "BR00116622", "BR00116624", "BR00116625", "BR00116627", "BR00116628",
             "BR00116629", "BR00116630", "BR00116631"]
            + [f"BR00120{i}" for i in range(523, 539)] + [f"BR00120{i}" for i in range(270, 278)]
            + ["BR00117010", "BR00117011", "BR00117012", "BR00117013", "BR00121434", "BR00121435", "BR00121440"])
cp = {b: "train" for b in cp_train}
cp.update({b: "dev_existing" for b in cp_dev})
cp.update({b: "final_existing" for b in cp_final})

units = {
    "version": "v3-ledger-1",
    "labels": ["train", "ho_open", "ho_sealed", "dev_existing", "final_existing", "banned"],
    "rule": "Every unit has exactly one label. An episode may touch only units labelled with its split, except unit "
            "types listed in shared_unit_types for its family and the explicit shared_exceptions. Unknown units are "
            "violations (fail closed). New units (e.g. downloaded CP plates) are added only via ledger/additions/*.json, "
            "which may add but never relabel.",
    "labs": {
        "brca_lsp": "shared_by_line",  # label comes from the cell line
        "mc_center2": "train", "mc_center3": "train", "mc_center4": "train", "mc_center5": "train",
        "mc_center1A_in_merged_csv": "banned", "mc_blank_center": "banned",
        "hms_center1_sciA": "ho_open", "hms_center1_sciB": "ho_sealed", "hms_center1_sciC": "ho_sealed",
        "hms_lincs_20256": "final_existing", "hms_lincs_20257": "final_existing", "hms_lincs_20258": "final_existing",
        "jump_moa_stain3": "shared_by_plate", "cpjump1": "shared_by_plate",
        "jump_moa_stain2": "dev_existing", "jump_moa_stain4": "final_existing", "jump_moa_stain5": "final_existing",
        "jump_target2": "final_existing", "nci60": "unassigned_until_W4",
    },
    "brca_lines": brca,
    "line_aliases": {"MCF10A (GM)": "MCF10A", "MCF10A-GM (Broad)": "MCF10A", "MCF10A-GM (DToxS)": "MCF10A",
                     "MCF10A-GM (HMS)": "MCF10A", "MCF10A-GM (MEP)": "MCF10A", "MCF10A-GM (Neuro)": "MCF10A"},
    "trained_normalised_lines": sorted({("MCF10A" if l == "MCF10A (GM)" else l) for l, s in brca.items() if s == "train"}),
    "cp_barcodes": dict(sorted(cp.items())),
    "cp_final_barcode_prefixes": ["BR001166", "BR0012052", "BR0012053", "BR0012027", "BR0012143", "BR0012144"],
    "cp_compound_partition": {"file": "assay_lab/cellpainting/data/compound_partition.json",
                              "train_keys": ["moa_train", "cmp_train_core"], "eval_keys": ["moa_eval", "cmp_eval_core"],
                              "train_label": "train", "eval_label": "eval_shared (dev+final; allowed in ho_* only)",
                              "banned": ["BRD-K32730239"]},
    "operators": {"v2": {"LEVEL": "train", "CTRL_RATIO": "train", "REPLICATE": "train", "AND": "train", "OR": "train",
                         "TREND": "heldout", "CONSISTENCY": "heldout", "AT_LEAST_K": "heldout"}},
    "growth_intents": ["loss", "half", "both", "either"],
    "shared_unit_types": {"growth": ["compound", "dose"], "v2": ["compound", "dose"], "kill": ["compound", "dose"],
                          "cp": ["dose"]},
    "shared_exceptions": [
        {"family": "growth", "split": ["ho_open", "ho_sealed"], "lab_prefix": "hms_center1_", "cell_line": "MCF10A",
         "why": "GH-X is 'new lab, trained cell line and compounds' (D5); disclosed"},
        {"family": "v2", "split": ["ho_open", "ho_sealed"], "lab_prefix": "hms_center1_", "cell_line": "MCF10A",
         "why": "VH lab cell uses center-1 (MCF10A, a trained line); descriptive only"},
    ],
    "growth_ho_lines": {"ho_open": [l for l in test_ho[:6]], "ho_sealed": [l for l in test_ho[6:]]},
    "decisions": {"D1": "JOIN", "D4": "keep final-shared BRCA lines in train (disclose)", "D5": "center-1 held-out only",
                  "D6": "download unused CPJUMP1 plates (verify first)", "D7": "eval_command default + opt-in --v3-sealed",
                  "source": "user via coordinator, Dec 4 ~14:15 PST"},
}
OUT.write_text(json.dumps(units, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({"brca": {s: sum(1 for v in brca.values() if v == s) for s in set(brca.values())},
                  "cp": {s: sum(1 for v in cp.values() if v == s) for s in set(cp.values())},
                  "ghl": units["growth_ho_lines"]}))
