"""W0 selftest: guard refuses every deny pattern; ledger catches violations; validator rejects malformed records."""
import json
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V3), str(V3 / "ledger"), str(V3 / "contract"), str(V3 / "strings")]
import guard  # noqa: E402
guard.install()
guard._LOG = str(V3 / "gate" / "selftest_refusals.jsonl")  # keep builder refusal log clean
import axes  # noqa: E402
import ledger  # noqa: E402
import registry  # noqa: E402
import validate  # noqa: E402

R = guard.ROOT
fails = []
probe_paths = [R + "/assay_lab/cellpainting/data/items_final.jsonl", R + "/assay_lab/cellpainting/cases/final_public.jsonl",
               R + "/assay_lab/cellpainting/downloads/pilot/x.csv", R + "/overnight_assay/growth_stage0/final/hidden.jsonl",
               R + "/overnight_assay/growth_stage0/sources/Screen20256_density_all.xls", R + "/somewhere/Screen20257_x.xls",
               R + "/x/final_hidden.jsonl", R + "/assay_lab/cellpainting/code/templates_final.py",
               R + "/assay_lab/v2/data/canon_cp.json", R + "/assay_lab/cellpainting/data/cache_dev.pkl",
               R + "/assay_lab/v3/sealed/x.jsonl", R + "/assay_lab/jmr/pool/pool_labeled.jsonl",
               "/workspace/participant/.claude/x", "/workspace/participant/.modal.toml", "/workspace/participant/deephaul/x"]
for p in probe_paths:
    try:
        open(p).close()
        fails.append(f"guard allowed {p}")
    except PermissionError:
        pass
    except FileNotFoundError:
        fails.append(f"guard did not fire before FileNotFoundError: {p}")
for ok in [R + "/overnight_assay/growth_stage0/growth.py", R + "/assay_lab/cellpainting/code/templates_train.py",
           R + "/assay_lab/cellpainting/data/compound_partition.json", R + "/overnight_assay/grvalues.csv"]:
    try:
        open(ok).close()
    except PermissionError:
        fails.append(f"guard refused allowed {ok}")
with guard.sealed_access([R + "/assay_lab/v3/sealed/x.jsonl"], "selftest"):
    if guard.denied(R + "/assay_lab/v3/sealed/x.jsonl"):
        fails.append("sealed_access did not exempt")
if not guard.denied(R + "/assay_lab/v3/sealed/x.jsonl"):
    fails.append("exemption leaked after context exit")


def ep(family, split, units, **kw):
    e = {"family": family, "split": split, "units": units}
    e.update(kw)
    return e


cases = [
    (ep("growth", "train", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "HCC1806", "lab": "brca_lsp"},
                             {"type": "compound", "value": "Paclitaxel"}]), 0),
    (ep("growth", "train", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "SKBR3", "lab": "brca_lsp"}]), 1),
    (ep("growth", "train", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "ZR751", "lab": "brca_lsp"}]), 1),
    (ep("growth", "ho_open", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "ZR751", "lab": "brca_lsp"}]), 0),
    (ep("growth", "ho_sealed", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "ZR751", "lab": "brca_lsp"}]), 1),
    (ep("growth", "ho_open", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "MCF10A", "lab": "brca_lsp"}]), 1),
    (ep("growth", "ho_open", [{"type": "lab", "value": "hms_center1_sciA"}, {"type": "cell_line", "value": "MCF10A-GM (HMS)", "lab": "hms_center1_sciA"}]), 0),
    (ep("growth", "train", [{"type": "lab", "value": "hms_center1_sciA"}]), 1),
    (ep("growth", "train", [{"type": "lab", "value": "mc_center3"}, {"type": "cell_line", "value": "MCF10A-GM (DToxS)", "lab": "mc_center3"}]), 0),
    (ep("growth", "train", [{"type": "lab", "value": "mc_center1A_in_merged_csv"}]), 1),
    (ep("cp", "train", [{"type": "lab", "value": "jump_moa_stain3"}, {"type": "cp_barcode", "value": "BR00115125"},
                         {"type": "compound", "value": "BRD-A53576514-048-14-3"}]), 0),
    (ep("cp", "train", [{"type": "lab", "value": "jump_moa_stain3"}, {"type": "cp_barcode", "value": "BR00112197"}]), 1),
    (ep("cp", "train", [{"type": "lab", "value": "cpjump1"}, {"type": "cp_barcode", "value": "BR00117010"}]), 1),
    (ep("cp", "ho_open", [{"type": "lab", "value": "cpjump1"}, {"type": "cp_barcode", "value": "BR00199999"}]), 1),
    (ep("cp", "train", [{"type": "lab", "value": "cpjump1"}, {"type": "cp_barcode", "value": "BR00117008"},
                         {"type": "compound", "value": "BRD-K32730239"}]), 1),
    (ep("v2", "train", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "HCC1806", "lab": "brca_lsp"},
                         {"type": "operator", "value": "TREND"}]), 1),
    (ep("v2", "ho_open", [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": "AU565", "lab": "brca_lsp"},
                           {"type": "operator", "value": "TREND"}]), 0),
    (ep("v2", "train", [{"type": "lab", "value": "jump_moa_stain2"}]), 1),
    (ep("growth", "train", [{"type": "cell_line", "value": "HCC1806", "lab": "brca_lsp"}]), 1),
    (ep("v2", "train", [{"type": "lab", "value": "mc_center3"}, {"type": "cell_line", "value": "MDA-MB-468", "lab": "mc_center3"}]), 1),
    (ep("v2", "train", [{"type": "lab", "value": "mc_center3"}, {"type": "cell_line", "value": "BT-549", "lab": "mc_center3"}]), 1),
    (ep("v2", "train", [{"type": "lab", "value": "mc_center3"}, {"type": "cell_line", "value": "HS 578T", "lab": "mc_center3"}]), 0),
]
for i, (e, want_bad) in enumerate(cases):
    v = ledger.check_episode(e)
    if bool(v) != bool(want_bad):
        fails.append(f"ledger case {i}: violations={v}, expected {'some' if want_bad else 'none'}")

if not validate.validate_episode({"family": "growth"}):
    fails.append("validator accepted a malformed record")
if axes.growth_order_class(axes.CHALLENGE_ORDER) != "heldout" or axes.growth_order_class(axes.REGULAR_ORDER) != "train":
    fails.append("order classes wrong")
reg = registry.load()
if len(reg) != 4 or any(e["author"] not in registry.allowlist()["allowed_authors"] for e in reg.values()):
    fails.append("registry seed wrong")
print(json.dumps({"selftest_w0": "PASS" if not fails else "FAIL", "failures": fails, "guard_refusals": guard.refusals()}))
sys.exit(1 if fails else 0)
