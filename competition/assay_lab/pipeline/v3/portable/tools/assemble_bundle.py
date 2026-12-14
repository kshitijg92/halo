"""Assemble portable/inputs_bundle/ from the project tree (run by the portable-copy author; judges use the result).

Usage: python3 -I -B assemble_bundle.py --cache-stem <dir>/cache_train [--src-root <repo root>] [--out <dir>] [--no-filter]
                                         [--drop <rel path>]...
  --cache-stem  the npz + json conversion of assay_lab/cellpainting/data/cache_train.pkl (tools/convert_cache.py)
  --no-filter   copy the filtered inputs unfiltered (A/B test of the filters' output-neutrality)
  --drop        leave an input out (test whether the chain reads it)
Writes <out>/files/<path relative to the rebuild root>, <out>/SHA256SUMS (bundled files), <out>/FETCH.tsv (inputs fetched from their
public source by fetch_inputs.sh: path, sha256, URL), <out>/MANIFEST.json (every input: category, mode, source, licence, filter).
Reads only allowlisted paths; refuses any path containing 'final' or 'sealed'. The out dir must not exist (or be empty).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_filters as BF  # noqa: E402

PROJECT = "project-authored (Halo assay-lab submission); redistribution decided by the owner"
V3TREE = "V3 pinned tree assay_lab/v3 (Dec 4 2026)"
HF_REV = "b968826d9c46dd6066d109eabc6255188de91218"
BRCA_REV = "1e5e073fde2f367c63e7e2ead96ee7bb9353d21f"
MCF_REV = "f72504c86f57b9ff1adead8a3feade2b235dbf05"
V3T_SRC = ("V3T tool-use rehearsal rows built by assay_lab/v3/tooluse_fix/build_rows.py (Dec 5 2026; see portable/provenance/tooluse_fix); "
           "sha256 pinned in tooluse_fix/rows/ROWS_MANIFEST.json, V3T_SFT_MANIFEST.json and PREREG_V3T.sha256")
V3T_LIC = ("assistant turns: base Qwen/Qwen3-8B's own greedy outputs (model Apache-2.0); system/user turns: function schemas and queries "
           "written by openai/gpt-oss-120b (Apache-2.0) through Nebius Token Factory, rendered with Qwen3's native tools template; "
           "redistribution under the provider's terms is the owner's decision")

# path (relative to the rebuild root), category, mode (bundle|fetch), source, licence, filter (name in bundle_filters) or None, url
ENTRIES = [
    # ---- V3 in-tree data (published with the V3 tree) ----
    ("assay_lab/v3/contract/schema.json", "v3 data", "bundle", V3TREE, PROJECT, None, None),
    ("assay_lab/v3/ledger/units.json", "v3 data", "bundle", V3TREE + " (unit ledger)", PROJECT, None, None),
    ("assay_lab/v3/ledger/additions/cp_new_plates.json", "v3 data", "bundle", V3TREE + " (ledger addition: D6 CP plates)", PROJECT, None, None),
    ("assay_lab/v3/strings/registry.jsonl", "v3 data", "bundle", V3TREE + " (string registry)", PROJECT, None, None),
    ("assay_lab/v3/strings/allowlist.json", "v3 data", "bundle", V3TREE + "; PREREG-pinned", PROJECT, None, None),
    ("assay_lab/v3/strings/registry.d/jmr_pool.jsonl", "v3 data", "bundle", V3TREE + "; PREREG-pinned", PROJECT, None, None),
    ("assay_lab/v3/strings/registry.d/kill.jsonl", "v3 data", "bundle", V3TREE + "; PREREG-pinned", PROJECT, None, None),
    ("assay_lab/v3/strings/registry.d/v2.jsonl", "v3 data", "bundle", V3TREE + "; PREREG-pinned", PROJECT, None, None),
    ("assay_lab/v3/strings/registry.d/wording.jsonl", "v3 data", "bundle",
     V3TREE + "; PREREG-pinned. Claim wordings written by Nebius-hosted models for V3 (train pool) and the held-out eval pool",
     PROJECT + "; model-generated text", "wording_train_pool_only", None),
    ("assay_lab/v3/v2/slot_spec.json", "v3 data", "bundle", V3TREE, PROJECT, "slot_spec_drop_examples", None),
    ("assay_lab/v3/kill/slot_spec.json", "v3 data", "bundle", V3TREE, PROJECT, "slot_spec_drop_examples", None),
    ("assay_lab/v3/v2/data/canon_brca.json", "v3 data (derived table)", "bundle",
     V3TREE + "; built by v3/v2/code/sources.py from grvalues.csv (labsyspharm/brca-profiling)", "derived from MIT-licensed data",
     "canon_brca_v3_train_only", None),
    ("assay_lab/v3/v2/data/canon_mc.json", "v3 data (derived table)", "bundle",
     V3TREE + "; built by v3/v2/code/sources.py from grvalues_merged.csv (labsyspharm/MCF10A_DR_reproducibility)",
     "derived from data whose source repo declares no licence (see README)", None, None),
    ("assay_lab/v3/v2/data/canon_cp_train.json", "v3 data (derived table)", "bundle",
     V3TREE + "; built by v3/v2/code/sources.py from cache_train (CC0 Cell Painting profiles)", "derived from CC0 data", None, None),
    ("assay_lab/v3/wording/eval_retry.json", "v3 data", "bundle", V3TREE + " (g1b_fixup retry indices; rerender --eval-retry)", PROJECT,
     "eval_retry_empty", None),
    # ---- V3T: the cached tool-use rehearsal rows (input of stage 'rehearsal', tooluse_fix/mix_v3t.py) ----
    ("assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl", "V3T data (rehearsal rows)", "bundle", V3T_SRC + "; 1,993 rows", V3T_LIC,
     None, None),
    ("assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl.meta.jsonl", "V3T data (rehearsal rows sidecar)", "bundle",
     "V3T rehearsal-row sidecar built by assay_lab/v3/tooluse_fix/build_rows.py (Dec 5 2026; see portable/provenance/tooluse_fix); "
     "sha256 pinned as meta_sha256 in tooluse_fix/rows/ROWS_MANIFEST.json; line-aligned item metadata (category, domain, request id, "
     "token counts); read by mix_v3t.py", "project-authored metadata", None, None),
    # ---- frozen code outside v3 (sha-pinned by envs/_common.py PINS or cp/gen.py PIN; byte-identical copies) ----
    ("overnight_assay/growth_stage0/growth.py", "frozen code", "bundle", "growth env (Stage 0), sha-pinned", PROJECT, None, None),
    ("overnight_assay/growth_stage0/model_dev.py", "frozen code", "bundle", "growth eval loop, sha-pinned", PROJECT, None, None),
    ("overnight_assay/chat.jinja", "frozen code", "bundle", "Halo's forced chat template, sha-pinned (PREREG)", PROJECT, None, None),
    ("assay_lab/cellpainting/code/env.py", "frozen code", "bundle", "CP env, sha-pinned", PROJECT, None, None),
    ("assay_lab/cellpainting/code/menu.py", "frozen code", "bundle", "CP menu, sha-pinned", PROJECT, None, None),
    ("assay_lab/cellpainting/code/run_base.py", "frozen code", "bundle", "CP eval runner (parse_action read by ast), sha-pinned", PROJECT, None, None),
    ("submission/halo/competition/assay_lab/envs/cellpainting/env.py", "frozen code", "bundle", "submitted CP env, sha-pinned", PROJECT, None, None),
    ("submission/halo/competition/assay_lab/envs/cellpainting/menu.py", "frozen code", "bundle", "submitted CP menu, sha-pinned", PROJECT, None, None),
    ("assay_lab/v2/code/engine.py", "frozen code", "bundle", "v2 engine, sha-pinned", PROJECT, None, None),
    ("assay_lab/v2/kill/code/kengine.py", "frozen code", "bundle", "kill engine, sha-pinned", PROJECT, None, None),
    ("assay_lab/v2/kill/code/engine.py", "frozen code", "bundle", "v2 engine copy, sha-pinned", PROJECT, None, None),
    ("assay_lab/modal/eval_v2sft.py", "frozen code", "bundle", "v2 eval runner; only its sha is checked (never imported)", PROJECT, None, None),
] + [(f"assay_lab/rigor_kit/halo_rigor/{f}", "frozen code", "bundle", "halo_rigor kit (rerender imports checks.leakage)", PROJECT, None, None)
     for f in ("__init__.py", "core.py", "halo.py", "io.py", "runs.py", "stats.py",
               "checks/__init__.py", "checks/baseline.py", "checks/compare.py", "checks/determinism.py", "checks/leakage.py",
               "checks/prereg.py", "checks/recipe.py")] + [
    # ---- project data outside v3 ----
    ("overnight_assay/protocol.json", "project data", "bundle", "growth Stage-0 protocol (BRCA line split, source URL + sha256)", PROJECT, None, None),
    ("assay_lab/cellpainting/data/compound_partition.json", "project data", "bundle", "CP compound train/eval partition", PROJECT,
     "partition_train_only", None),
    ("assay_lab/cellpainting/data/cache_train.json", "derived data (pickle replacement)", "bundle",
     "cache_train.pkl (sha256 1b138ca6...) converted by tools/convert_cache.py; built by assay_lab/cellpainting/code/make_cache.py "
     "from 15 CC0 CellProfiler profiles (tools/upstream_cp_raw.tsv)", "derived from CC0 data", None, None),
    ("assay_lab/cellpainting/data/cache_train.npz", "derived data (pickle replacement)", "bundle", "as cache_train.json", "derived from CC0 data", None, None),
    ("assay_lab/v2/data/canon_brca.json", "project data (derived table)", "bundle",
     "v2-era canon built from grvalues.csv (labsyspharm/brca-profiling); read by the kill builder", "derived from MIT-licensed data",
     "canon_brca_v2_train_lines_only", None),
    # ---- fetched from the public source at a pinned revision (not shipped) ----
    ("overnight_assay/grvalues.csv", "public data", "fetch", f"labsyspharm/brca-profiling @ {BRCA_REV}, data/grvalues.csv",
     "MIT (repo LICENSE, Laboratory of Systems Pharmacology @ Harvard)", None,
     f"https://raw.githubusercontent.com/labsyspharm/brca-profiling/{BRCA_REV}/data/grvalues.csv"),
    ("overnight_assay/source_rl/grvalues_merged.csv", "public data", "fetch", f"labsyspharm/MCF10A_DR_reproducibility @ {MCF_REV}, grvalues_merged.csv",
     "no licence file in the source repo (GitHub reports none); fetched, not redistributed", None,
     f"https://raw.githubusercontent.com/labsyspharm/MCF10A_DR_reproducibility/{MCF_REV}/grvalues_merged.csv"),
] + [(f"day1_tests/assay_v2/hf/qwen3-8b/{f}", "tokenizer", "fetch", f"Hugging Face Qwen/Qwen3-8B @ {HF_REV}", "Apache-2.0 (model repo LICENSE)", None,
      f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{HF_REV}/{f}")
     for f in ("tokenizer.json", "tokenizer_config.json", "config.json")]

# Inputs of the original rerun tree that the portable chain never opens (Python open() trace of a full rebuild) and that were then
# left out with all 18 pins still matching. Listed in MANIFEST.json so the omission is visible.
NOT_SHIPPED = {
    "assay_lab/v3/contract/quotas.json": "never opened by the train chain (PREREG-pinned; part of the V3 tree)",
    "assay_lab/v3/strings/protected_sources.json": "never opened by the train chain",
    "assay_lab/v3/strings/registry.d/growth.jsonl": "an output: the growth stage writes it (pinned, checked)",
    "assay_lab/v3/strings/registry.d/cp.jsonl": "an output: the cp stage writes it (pinned, checked)",
    "assay_lab/v3/v2/data/canon_center1.json": "never opened by the train chain; holds only the held-out center-1 labs (one ho_open, two ho_sealed)",
    "assay_lab/rigor_kit/halo_rigor/{__main__,cli,selftest}.py": "never imported by the chain",
    "day1_tests/assay_v2/hf/qwen3-8b/{vocab.json,merges.txt}": "not opened: the fast tokenizer loads tokenizer.json",
}

SRC_OF = {"assay_lab/cellpainting/data/cache_train.json": "@cache.json", "assay_lab/cellpainting/data/cache_train.npz": "@cache.npz"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=str(PORT.parents[2]))
    ap.add_argument("--cache-stem", required=True)
    ap.add_argument("--out", default=str(PORT / "inputs_bundle"))
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--drop", action="append", default=[])
    a = ap.parse_args()
    src, out = Path(a.src_root), Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing: {out} exists and is not empty")
    files = out / "files"
    files.mkdir(parents=True, exist_ok=True)
    unknown = set(a.drop) - {e[0] for e in ENTRIES}
    if unknown:
        sys.exit(f"--drop: not an input: {sorted(unknown)}")
    manifest, sums, fetch = [], [], []
    for rel, cat, mode, source, lic, filt, url in ENTRIES:
        if "final" in rel.lower() or "sealed" in rel.lower():
            sys.exit(f"refusing {rel}")
        if rel in a.drop:
            continue
        rec = {"path": rel, "category": cat, "mode": mode, "source": source, "licence": lic}
        if mode == "fetch":
            orig = src / rel
            want = sha(orig)
            rec.update(sha256=want, bytes=orig.stat().st_size, url=url)
            fetch.append((rel, want, url))
        else:
            s = SRC_OF.get(rel)
            orig = Path(a.cache_stem + s[6:]) if s else src / rel
            dst = files / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if filt and not a.no_filter:
                data, note = getattr(BF, filt)(orig.read_bytes(), src)
                dst.write_bytes(data)
                rec.update(filter=filt, filter_note=note, original_sha256=sha(orig), original_bytes=orig.stat().st_size)
            else:
                shutil.copyfile(orig, dst)
                if s is None:
                    assert sha(dst) == sha(orig)
            rec.update(sha256=sha(dst), bytes=dst.stat().st_size)
            sums.append((rec["sha256"], "files/" + rel))
        manifest.append(rec)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for h, p in sorted(sums, key=lambda x: x[1])))
    (out / "FETCH.tsv").write_text("# path (under files/)\tsha256\tURL  -- fetched by fetch_inputs.sh, never shipped\n" +
                                   "".join(f"{p}\t{h}\t{u}\n" for p, h, u in fetch))
    (out / "MANIFEST.json").write_text(json.dumps({"inputs": manifest, "filters_applied": not a.no_filter, "dropped": a.drop,
                                                   "not_shipped": NOT_SHIPPED}, indent=1, ensure_ascii=False) + "\n")
    tot = sum(r["bytes"] for r in manifest if r["mode"] == "bundle")
    print(json.dumps({"bundled_files": len(sums), "bundled_bytes": tot, "fetched_files": len(fetch),
                      "fetched_bytes": sum(r["bytes"] for r in manifest if r["mode"] == "fetch")}))


if __name__ == "__main__":
    main()
