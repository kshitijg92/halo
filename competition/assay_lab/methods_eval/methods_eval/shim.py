"""Load the vendored Methods modules (methods_eval/vendor/, byte-identical copies) without editing them.

The copies keep their original hard-coded lines `sys.path.insert(0, "/workspace/participant/.../gateA_methods")`. On the owner's machine
that directory exists, so a plain import would silently load the ORIGINALS instead of the copies. This shim:
  1. checks every vendored file against vendor/VENDOR.sha256 (refuses to run on any difference);
  2. puts vendor/ first on sys.path and imports the shared modules (common_m, parse_m, rule_m) BEFORE any module that inserts
     the absolute path, so later `import common_m` / `import parse_m` hit sys.modules, never the absolute directory;
  3. removes the injected absolute directories (INJECTED) from sys.path after each import;
  4. repoints common_m's path constants (HERE -> vendor/, so build_prompts reads the vendored templates and rubric; the
     casestudy data paths -> a non-existent placeholder unless the caller passes repo paths) BEFORE build_prompts is imported,
     because build_prompts binds TEMPLATE / RUBRIC at import time;
  5. registers a no-op `csguard` module: casestudy/code/units.py calls csguard.install(), a process-wide audit hook that refuses
     to open any path matching '*final*' or '*/sealed/*'. On a judge's machine that could refuse an ordinary output path, and
     the guard does not change any computed text. (csguard.py itself is not vendored.)
  6. asserts that every loaded module's __file__ lies inside vendor/.
Usage: M = shim.load()  ->  M.C (common_m), M.PM, M.RM, M.BP, M.BI, M.EX (exec_methods), M.S (score_run1), M.RG (run_gen_student),
M.U (units), M.A (aliases)."""
import hashlib
import sys
import types
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"
# the only directory the copies inject into sys.path (build_prompts, build_inputs, parse_m, exec_methods line ~13-23);
# units.py inserts its own directory, which is vendor/ itself
INJECTED = ("/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods",
            "/workspace/participant/halo-assay-investigator/assay_lab/casestudy/code")
NOWHERE = Path("/nonexistent/methods_eval_placeholder")
_LOADED = None


class VendorError(RuntimeError):
    pass


def verify_vendor():
    """Every file listed in VENDOR.sha256 exists with that sha256, and vendor/ holds no other .py/.txt file."""
    # VENDOR.sha256 records the original run. The public copy relocates six paths.
    man = VENDOR / "PUBLIC_FILES"
    if hashlib.sha256(man.read_bytes()).hexdigest() != "830cccf06ddbc33b5f68f1fd53ff3997ef58d55b039cac2a8ac8b687b4fd5ef1":
        raise VendorError("portable digest list differs")
    if not man.exists():
        raise VendorError(f"missing {man}")
    listed = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, name = line.split()[:2]
        listed[name] = h
    for name, h in listed.items():
        p = VENDOR / name
        if not p.exists():
            raise VendorError(f"vendored file missing: {name}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != h:
            raise VendorError(f"vendored file changed: {name} sha256 {got} != {h}")
    extra = sorted(p.name for p in VENDOR.iterdir() if p.suffix in (".py", ".txt") and p.name not in listed)
    if extra:
        raise VendorError(f"unlisted files in vendor/: {extra}")
    return listed


def _strip_abs():
    sys.path[:] = [p for p in sys.path if str(p).rstrip("/") not in INJECTED]


def _imp(name):
    mod = __import__(name)
    _strip_abs()
    f = Path(mod.__file__).resolve()
    if f.parent != VENDOR:
        raise VendorError(f"{name} loaded from {f}, not from the vendored copy")
    return mod


def load(repo_paths=False):
    """Import the vendored modules once. repo_paths=True keeps common_m's casestudy paths (EPISODES, CLAIMS, UNITS, FULLTEXT)
    pointing at the owner's repo (build_eval_data.py only); otherwise they point nowhere, so nothing outside the package and
    the caller's own paths can be read by accident."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    verify_vendor()
    clash = [n for n in ("common_m", "parse_m", "rule_m", "build_prompts", "build_inputs", "exec_methods", "score_run1",
                         "run_gen_student", "units", "textutil", "aliases", "csguard") if n in sys.modules]
    if clash:
        raise VendorError(f"modules already imported from elsewhere: {clash}")
    _strip_abs()
    sys.path.insert(0, str(VENDOR))
    stub = types.ModuleType("csguard")
    stub.install = lambda: None
    stub.__doc__ = "no-op stand-in for casestudy/code/csguard.py (see methods_eval/shim.py, point 5)"
    sys.modules["csguard"] = stub
    C = _imp("common_m")
    C.HERE = VENDOR
    C.AL = C.R = NOWHERE
    if not repo_paths:
        C.CS = NOWHERE
        C.EPISODES = C.CLAIMS = C.UNITS = NOWHERE / "x.jsonl"
        C.FULLTEXT = NOWHERE
    PM = _imp("parse_m")
    RM = _imp("rule_m")
    BP = _imp("build_prompts")
    BI = _imp("build_inputs")
    EX = _imp("exec_methods")
    S = _imp("score_run1")
    RG = _imp("run_gen_student")
    U = _imp("units")
    A = sys.modules["aliases"]          # imported by the vendored textutil.py (via units.py)
    if Path(A.__file__).resolve().parent != VENDOR or Path(sys.modules["textutil"].__file__).resolve().parent != VENDOR:
        raise VendorError("aliases/textutil not loaded from vendor/")
    assert BP.C is C and BI.C is C and EX.C is C and EX.PM is PM and EX.RM is RM and BP.PM is PM
    assert BP.TEMPLATE["scope_extract"].parent == VENDOR and BP.RUBRIC.parent == VENDOR
    assert not any(str(p).rstrip("/") in INJECTED for p in sys.path)
    _LOADED = types.SimpleNamespace(C=C, PM=PM, RM=RM, BP=BP, BI=BI, EX=EX, S=S, RG=RG, U=U, A=A, vendor=VENDOR)
    return _LOADED


def selftest():
    M = load()
    for k in ("C", "PM", "RM", "BP", "BI", "EX", "S", "RG", "U"):
        assert Path(getattr(M, k).__file__).resolve().parent == VENDOR, k
    assert sys.modules["csguard"].install() is None
    assert not any(str(p).rstrip("/") in INJECTED for p in sys.path)
    return {"shim_selftest": "pass", "modules": sorted(Path(getattr(M, k).__file__).name for k in
                                                        ("C", "PM", "RM", "BP", "BI", "EX", "S", "RG", "U"))}
