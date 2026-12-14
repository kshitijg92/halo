"""Build portable/code/ from the pinned V3 train-chain code by explicit, counted text patches (run by the portable-copy author).

Usage: python3 -I -B make_portable.py [--src-root <repo root>]   (default: the repo that contains this portable/ folder)
Reads only the allowlisted train-chain .py files under assay_lab/v3 (never a *final* or */sealed/* path), applies the patches below
(each `old` must occur exactly `n` times, else it stops), adds the two new files that already live in portable/code (cache_io.py,
train/jm_check.py), and writes:
  portable/code/assay_lab/v3/<file>   patched or unchanged copies
  portable/CODE_MAP.json              per file: original sha256, portable sha256, patched?, the reasons
  portable/PATCH.diff                 unified diff original -> portable
Patch classes:
  path   : hardcoded /workspace/participant/halo-assay-investigator[...] -> resolved from the file's own location (__file__)
  sha    : generator.code_sha256 provenance kept at the pinned original's value (a constant), so the episode files stay byte-identical
  cache  : the CP train cache is read from npz + json (cache_io.py) instead of cache_train.pkl
  jm     : the JM-era validation in train/tokens.py is split out to train/jm_check.py (optional); the main chain reads no JM file
  loud   : wording/rerender.py fails on a missing v2/kill slot_spec.json instead of skipping it
V4 (stage 'v4', added Dec 6 2026): the 7 files of assay_lab/v4/build (V4_FILES) are copied UNCHANGED to portable/code/assay_lab/v4/build
(no patch at all: build_v4.py writes the sha256 of every .py in its folder into the pinned V4_SFT_MANIFEST.json, and none of them has an
absolute path). Their CODE_MAP.json keys are relative to assay_lab/v3, i.e. '../v4/build/<file>'; the copy must equal the original.
"""
import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
OUT = PORT / "code"


def P(depth):
    """Expression for assay_lab/v3 as a str, for a file `depth` folders below it (needs no import)."""
    return f'str(__import__("pathlib").Path(__file__).resolve().parents[{depth}])'


H = "/workspace/participant/halo-assay-investigator"
V3S = H + "/assay_lab/v3"
ORIG_SHA = {  # pinned originals' generator.code_sha256 (cross-checked against the pinned growth/cp/v2/kill train.jsonl files)
    "growth": "dbe6c1633c127fe309a14005ae1ccc3a713b8e126f186f2da29fd56f798d7b66",
    "cp": "6680b8932e37c2916016e52c75622ba86bf859e3a9cc831164d9e76f7656d12d",
    "v2": "385f00c23b367cc35b89dfbe796dce2d3b57249dbf7df5a521880346c93c9714",
    "kill": "0e431304eb981153f76b02692b2b487dec11e040e73cf1b9b36be460663ded71",
}
SHA_NOTE = "# PORTABLE (sha): the pinned original's value, so generator.code_sha256 and the pinned episode files stay byte-identical; see portable/CODE_MAP.json"
CPW_OLD = f'CP = Path("{V3S}/cp/work")  # V3 W3 patch: was Path(__file__).resolve().parents[1]'
CPW_NEW = 'CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]'

PATCHES = {
    "guard.py": [
        ("path", f'ROOT = "{H}"\nHOME = "/workspace/participant"\n',
         'ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # PORTABLE (path): <root>/assay_lab/v3/guard.py\n'
         'HOME = os.path.expanduser("~")  # PORTABLE (path)\n', 1),
    ],
    "envs/_common.py": [
        ("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1),
        ("path", f'ROOT = Path("{H}")\n', "ROOT = Path(V3).parents[1]  # PORTABLE (path)\n", 1),
    ],
    "growth/gen.py": [
        ("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1),
        ("sha", "CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()\n",
         f'CODE_SHA = "{ORIG_SHA["growth"]}"  {SHA_NOTE}\n', 1),
    ],
    "cp/gen.py": [
        ("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1),
        ("path", f'ROOT = Path("{H}")\n', "ROOT = Path(V3).parents[1]  # PORTABLE (path)\n", 1),
        ("sha", 'def code_sha() -> str:\n    h = hashlib.sha256()\n'
                '    for p in [CPV3 / "gen.py", CPV3 / "routes.py", CPV3 / "frames_train.py"] + sorted(BC.glob("*.py")):\n'
                '        h.update(p.name.encode()); h.update(p.read_bytes())\n    return h.hexdigest()\n',
         f'def code_sha() -> str:\n    {SHA_NOTE}\n    return "{ORIG_SHA["cp"]}"\n', 1),
    ],
    "cp/sft_render.py": [
        ("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1),
        ("path", f'ROOT = Path("{H}")\n', "ROOT = Path(V3).parents[1]  # PORTABLE (path)\n", 1),
    ],
    "cp/build_code/assign_claims.py": [("path", CPW_OLD + "\n", CPW_NEW + "\n", 1)],
    "cp/build_code/check_set.py": [("path", CPW_OLD + "\n", CPW_NEW + "\n", 1)],
    "cp/build_code/env.py": [("path", CPW_OLD + "\n", CPW_NEW + "\n", 1)],
    "cp/build_code/build.py": [("path", CPW_OLD + "\n", CPW_NEW + "\n", 1)],
    "cp/build_code/make_cache.py": [
        ("path", CPW_OLD + "\n", CPW_NEW + "\n", 1),
        ("path", f'PART = Path("{H}/assay_lab/cellpainting/data/compound_partition.json")  # V3 W3 patch: read-only\n',
         'PART = Path(__file__).resolve().parents[4] / "assay_lab/cellpainting/data/compound_partition.json"  # PORTABLE (path); V3 W3 patch: read-only\n', 1),
    ],
    "cp/build_code/engine.py": [
        ("cache", "import pickle\n", "# PORTABLE (cache): no pickle; the train cache is npz + json (cache_io.py)\n", 1),
        ("path", CPW_OLD + "\n", CPW_NEW + "\n", 1),
        ("path", f'ORIG_DATA = Path("{H}/assay_lab/cellpainting/data")  # V3 W3 patch: read-only source of cache_train.pkl\n',
         'ORIG_DATA = Path(__file__).resolve().parents[4] / "assay_lab/cellpainting/data"  # PORTABLE (path); read-only source of the train cache\n', 1),
        ("cache", '        return pickle.load(open(ORIG_DATA / "cache_train.pkl", "rb"))\n',
         '        return _load_train_cache()  # PORTABLE (cache): was pickle.load(open(ORIG_DATA / "cache_train.pkl", "rb"))\n', 1),
        ("cache", "@lru_cache(maxsize=3)\ndef cache(split):\n",
         "def _load_train_cache():  # PORTABLE (cache)\n"
         "    import importlib.util\n"
         '    spec = importlib.util.spec_from_file_location("v3_cp_cache_io", Path(__file__).resolve().parent / "cache_io.py")\n'
         "    mod = importlib.util.module_from_spec(spec)\n"
         "    spec.loader.exec_module(mod)\n"
         '    return mod.load(ORIG_DATA / "cache_train")\n\n\n'
         "@lru_cache(maxsize=3)\ndef cache(split):\n", 1),
    ],
    "cp/build_code/sources.py": [
        ("path", CPW_OLD + "\n", CPW_NEW + "\n", 1),
        ("path", f'V4DL = Path("{H}/day1_tests/assay_v4/downloads/pilot")\n'
                 'CIM = Path("/workspace/participant/biology-eval-feasibility/continuation/crossed_position_source/task/input")\n'
                 'CPJ = Path("/workspace/participant/biology-eval-feasibility/data/cpjump1/profiles")\n',
         '_ROOT = Path(__file__).resolve().parents[4]  # PORTABLE (path): upstream raw profiles (not read by the train chain)\n'
         'V4DL = _ROOT / "day1_tests/assay_v4/downloads/pilot"  # PORTABLE (path)\n'
         'CIM = _ROOT / "upstream/crossed_position_source/task/input"  # PORTABLE (path): was ~/biology-eval-feasibility/continuation/...\n'
         'CPJ = _ROOT / "upstream/cpjump1/profiles"  # PORTABLE (path): was ~/biology-eval-feasibility/data/cpjump1/profiles\n', 1),
        ("path", f'    HO = Path("{V3S}/cp/downloads_20261204")\n',
         '    HO = _ROOT / "assay_lab/v3/cp/downloads_20261204"  # PORTABLE (path)\n', 1),
    ],
    "v2/gen.py": [
        ("path", f'V3 = Path("{V3S}")\n', f"V3 = Path({P(1)})  # PORTABLE (path)\n", 1),
        ("sha", 'def code_sha():\n    h = hashlib.sha256()\n    for p in [Path(__file__)] + sorted((HERE / "code").glob("*.py")):\n'
                '        h.update(p.name.encode() + b"\\0" + p.read_bytes())\n    return h.hexdigest()\n',
         f'def code_sha():\n    {SHA_NOTE}\n    return "{ORIG_SHA["v2"]}"\n', 1),
    ],
    "v2/code/sources.py": [
        ("path", f'V3 = Path("{V3S}")\n', f"V3 = Path({P(2)})  # PORTABLE (path)\n", 1),
        ("path", f'ROOT = Path("{H}")\n', "ROOT = V3.parents[1]  # PORTABLE (path)\n", 1),
        ("cache", 'CP_CACHE = ROOT / "assay_lab/cellpainting/data/cache_train.pkl"\n',
         'CP_CACHE = ROOT / "assay_lab/cellpainting/data/cache_train"  # PORTABLE (cache): npz + json stem (was cache_train.pkl)\n', 1),
        ("cache", '    import pickle\n    import numpy as np\n    no_final(CP_CACHE)\n    d = pickle.load(open(CP_CACHE, "rb"))\n',
         '    import importlib.util  # PORTABLE (cache): npz + json via cp/build_code/cache_io.py instead of pickle\n'
         '    import numpy as np\n    no_final(CP_CACHE)\n'
         '    spec = importlib.util.spec_from_file_location("v3_cp_cache_io", V3 / "cp/build_code/cache_io.py")\n'
         '    cio = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(cio)\n'
         '    d = cio.load(CP_CACHE)\n', 1),
        ("cache", '        write("cp_train", recs, {"file": str(CP_CACHE), "sha256": sha_file(CP_CACHE), "split": "train",\n',
         '        write("cp_train", recs, {"file": str(CP_CACHE) + ".npz", "sha256": sha_file(str(CP_CACHE) + ".npz"), "split": "train",  # PORTABLE (cache)\n', 1),
    ],
    "v2/code/oracle.py": [("path", f'sys.path.insert(0, "{V3S}")\n', f"sys.path.insert(0, {P(2)})  # PORTABLE (path)\n", 1)],
    "v2/code/verify_independent.py": [("path", f'sys.path.insert(0, "{V3S}")\n', f"sys.path.insert(0, {P(2)})  # PORTABLE (path)\n", 1)],
    "kill/gen.py": [("path", f'import sys; sys.path.insert(0, "{V3S}"); import guard; guard.install()  # noqa: E401,E702\n',
                     f"import sys; sys.path.insert(0, {P(1)}); import guard; guard.install()  # noqa: E401,E702  PORTABLE (path)\n", 1)],
    "kill/code/kgen.py": [
        ("sha", "        h = hashlib.sha256()\n"
                '        for f in sorted(HERE.glob("*.py")) + [f for f in (KILL3 / "gen.py",) if f.exists()]:\n'
                '            h.update(f.name.encode() + b"\\0" + f.read_bytes())\n        _CODE_SHA.append(h.hexdigest())\n',
         f'        {SHA_NOTE}\n        _CODE_SHA.append("{ORIG_SHA["kill"]}")\n', 1),
    ],
    "wording/rerender.py": [
        ("path", f'sys.path.insert(0, "{V3S}")\n', f"sys.path.insert(0, {P(1)})  # PORTABLE (path)\n", 1),
        ("path", f'sys.path.insert(0, "{V3S}/strings")\nsys.path.insert(0, "{V3S}/wording")\n',
         f'sys.path.insert(0, {P(1)} + "/strings")  # PORTABLE (path)\nsys.path.insert(0, {P(1)} + "/wording")  # PORTABLE (path)\n', 1),
        ("path", f'V3 = Path("{V3S}")\n', f"V3 = Path({P(1)})  # PORTABLE (path)\n", 1),
        ("path", f'sys.path.append("{V3S}/gate")  # appended: wording modules keep priority\nsys.path.append("{H}/assay_lab/rigor_kit")\n',
         'sys.path.append(str(V3 / "gate"))  # appended: wording modules keep priority  PORTABLE (path)\n'
         'sys.path.append(str(V3.parents[1] / "assay_lab/rigor_kit"))  # PORTABLE (path)\n', 1),
        ("loud", '            if not p.exists():\n                continue\n',
         '            if not p.exists():  # PORTABLE (loud): the original skipped a missing slot_spec silently, which changes the wording pools\n'
         '                raise SystemExit(f"rerender: required {fam}/slot_spec.json is missing ({p})")\n', 1),
    ],
    "train/render_sft.py": [("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1)],
    # V3T (tool-use rehearsal mix; added Dec 6 2026): relative paths only
    "tooluse_fix/mix_v3t.py": [
        ("path", "Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B mix_v3t.py\"\"\"",
         "Run: <python of portable/requirements.txt> -I -B mix_v3t.py   (PORTABLE (path): was a home-directory venv)\"\"\"", 1),
        ("path", f'sys.path.insert(0, "{V3S}")\n', f"sys.path.insert(0, {P(1)})  # PORTABLE (path)\n", 1),
    ],
    "tooluse_fix/v3t_common.py": [
        ("path", f'ROOT = Path("{H}")\n', "ROOT = Path(__file__).resolve().parents[3]  # PORTABLE (path): <root>/assay_lab/v3/tooluse_fix/v3t_common.py\n", 1),
    ],
    "train/mix_v3.py": [
        ("path", f'sys.path.insert(0, "{V3S}")\n', f"sys.path.insert(0, {P(1)})  # PORTABLE (path)\n", 1),
        ("path", f'V3 = Path("{V3S}")\n', f"V3 = Path({P(1)})  # PORTABLE (path)\n", 1),
    ],
    "train/tokens.py": [
        ("path", f'V3 = "{V3S}"\n', f"V3 = {P(1)}  # PORTABLE (path)\n", 1),
        ("jm", "def recorded_tokenizer_hashes():\n    out = {}\n    for name in (\"jm_src.log\", \"rep_src.log\"):\n        p = C.LAB / \"modal/logs\" / name\n",
         "def recorded_tokenizer_hashes(lab=None):  # PORTABLE (jm): called only by train/jm_check.py (optional)\n"
         "    lab = Path(lab) if lab else C.LAB\n    out = {}\n    for name in (\"jm_src.log\", \"rep_src.log\"):\n        p = lab / \"modal/logs\" / name\n", 1),
        ("jm", '    src = (C.LAB / "modal/check_dump.py").read_text()\n', '    src = (lab / "modal/check_dump.py").read_text()\n', 1),
        ("jm", "def validate_jm(H):\n    rows = C.load_jsonl(JMG) + C.load_jsonl(JMCP)\n",
         "def validate_jm(H, jmg=JMG, jmcp=JMCP, dump=DUMP):  # PORTABLE (jm): called only by train/jm_check.py (optional)\n"
         "    rows = C.load_jsonl(jmg) + C.load_jsonl(jmcp)\n", 1),
        ("jm", "    dump = C.load_jsonl(DUMP)\n", "    dump = C.load_jsonl(dump)\n", 1),
        ("jm", "    rec = recorded_tokenizer_hashes()\n",
         "    rec = {}  # PORTABLE (jm): the JM-era Modal logs are read only by train/jm_check.py (optional)\n", 1),
        ("jm", '    res["jm_validation"] = validate_jm(H)\n'
               '    print("JM validation", json.dumps({k: v for k, v in res["jm_validation"].items() if k != "failures"}), flush=True)\n',
         '    res["jm_validation"] = "split out (PORTABLE): optional train/jm_check.py validates on the JM-era rows and collator dump"\n', 1),
    ],
}

CODE_FILES = [  # the V3 train-chain code, relative to assay_lab/v3 (= rerun_check/make_tree.sh's allowlist, .py only)
    "guard.py", "contract/axes.py", "contract/validate.py", "ledger/ledger.py", "strings/registry.py",
    "envs/_common.py", "envs/_engine.py", "envs/cp_adapter.py", "envs/growth_adapter.py", "envs/kill_adapter.py", "envs/v2_adapter.py",
    "growth/gen.py", "cp/gen.py", "cp/routes.py", "cp/frames_train.py", "cp/sft_render.py",
    "v2/gen.py", "kill/gen.py", "wording/rerender.py", "wording/slotgroups.py", "gate/textnorm.py",
    "train/render_sft.py", "train/tokens.py", "train/mix_v3.py", "train/schedule_v3.py",
    "cp/build_code/ORIGINAL_SHA256SUMS",
    "tooluse_fix/mix_v3t.py", "tooluse_fix/v3t_common.py",  # V3T stage 'rehearsal'
]
DIRS = ["cp/build_code", "v2/code", "kill/code"]
NEW_FILES = ["cp/build_code/cache_io.py", "train/jm_check.py"]  # portable-only, written by hand in portable/code
V4_FILES = ["build_v4.py", "episode_v4.py", "expected_v4.sha256", "gen_kill_extra.py", "provenance.py", "stage_v4.sh", "v4lib.py"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=str(PORT.parents[2]))
    a = ap.parse_args()
    v3 = Path(a.src_root) / "assay_lab/v3"
    files = list(CODE_FILES)
    for d in DIRS:
        files += sorted(f"{d}/{p.name}" for p in (v3 / d).iterdir() if p.is_file() and p.suffix == ".py")
    assert len(files) == len(set(files))
    unknown = set(PATCHES) - set(files)
    assert not unknown, unknown
    cmap, diffs = {}, []
    for rel in files:
        if "final" in rel or "sealed" in rel:
            sys.exit(f"refusing {rel}")
        src = (v3 / rel).read_bytes()
        text = src.decode()
        reasons = []
        for kind, old, new, n in PATCHES.get(rel, []):
            got = text.count(old)
            if got != n:
                sys.exit(f"{rel}: patch [{kind}] expects {n} occurrence(s), found {got}:\n{old}")
            text = text.replace(old, new)
            reasons.append(kind)
        if H in text or "/workspace/participant" in text:
            sys.exit(f"{rel}: an absolute home path is left")
        out = OUT / "assay_lab/v3" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        cmap[rel] = {"original_sha256": sha(src), "portable_sha256": sha(text.encode()), "patched": bool(reasons),
                     "patch_kinds": sorted(set(reasons))}
        if reasons:
            diffs += difflib.unified_diff(src.decode().splitlines(True), text.splitlines(True),
                                          f"a/assay_lab/v3/{rel}", f"b/assay_lab/v3/{rel}")
    v4b = Path(a.src_root) / "assay_lab/v4/build"  # V4 stage: unchanged copies (see the docstring)
    extra = sorted(p.name for p in v4b.iterdir() if p.is_file() and p.name not in V4_FILES and p.suffix in (".py", ".sh", ".sha256"))
    assert not extra, f"assay_lab/v4/build has files not in V4_FILES: {extra}"
    for name in V4_FILES:
        if "final" in name or "sealed" in name:
            sys.exit(f"refusing {name}")
        src = (v4b / name).read_bytes()
        if H.encode() in src or b"/workspace/participant" in src:
            sys.exit(f"v4/build/{name}: an absolute home path")
        out = OUT / "assay_lab/v4/build" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(src)
        if (out.stat().st_mode & 0o111) != ((v4b / name).stat().st_mode & 0o111):
            out.chmod((v4b / name).stat().st_mode & 0o777)
        assert sha(out.read_bytes()) == sha(src)
        cmap[f"../v4/build/{name}"] = {"original_sha256": sha(src), "portable_sha256": sha(src), "patched": False,
                                       "patch_kinds": [], "copied_from": f"assay_lab/v4/build/{name}"}
    for rel in NEW_FILES:
        p = OUT / "assay_lab/v3" / rel
        assert p.exists(), f"missing portable-only file {p}"
        cmap[rel] = {"original_sha256": None, "portable_sha256": sha(p.read_bytes()), "patched": None, "patch_kinds": ["new"]}
    doc = {"note": "portable/code/assay_lab/v3 vs the pinned V3 train-chain code (assay_lab/v3). Unpatched files are byte-identical.",
           "original_generator_code_sha256": ORIG_SHA, "files": dict(sorted(cmap.items()))}
    (PORT / "CODE_MAP.json").write_text(json.dumps(doc, indent=1) + "\n")
    (PORT / "PATCH.diff").write_text("".join(diffs))
    n_p = sum(1 for v in cmap.values() if v["patched"])
    print(json.dumps({"files": len(cmap), "patched": n_p, "unchanged": sum(1 for v in cmap.values() if v["patched"] is False),
                      "new": len(NEW_FILES)}))


if __name__ == "__main__":
    main()
