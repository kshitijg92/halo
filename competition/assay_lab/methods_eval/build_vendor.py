"""Copy the Methods files the eval needs into methods_eval/vendor/ byte-for-byte and write vendor/VENDOR.sha256.
Run on the owner's machine only (it reads the repo); the copies are what ships. Stdlib only.
Usage: python3 -I -B build_vendor.py            (copy + write VENDOR.sha256)
       python3 -I -B build_vendor.py --check    (compare the vendored copies with the repo originals; exit 1 on any difference)
No copy is edited. The hard-coded sys.path lines inside the copies are neutralised at import time by methods_eval/shim.py."""
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "methods_eval" / "vendor"
AL = Path("/workspace/participant/halo-assay-investigator/assay_lab")
# vendored name -> origin (relative to assay_lab/)
FILES = {
    # Methods test pipeline (gateA_methods): inputs -> prompts -> parse -> rule -> per-claim prediction
    "common_m.py": "gateA_methods/common_m.py",
    "build_inputs.py": "gateA_methods/build_inputs.py",
    "build_prompts.py": "gateA_methods/build_prompts.py",
    "parse_m.py": "gateA_methods/parse_m.py",
    "rule_m.py": "gateA_methods/rule_m.py",
    "exec_methods.py": "gateA_methods/exec_methods.py",
    "prompt_direct.txt": "gateA_methods/prompt_direct.txt",
    "prompt_extract.txt": "gateA_methods/prompt_extract.txt",
    "rubric.txt": "gateA_methods/rubric.txt",
    # scorer (predicted / metrics) the one-time test used, unchanged
    "score_run1.py": "methods_train/run1/score_run1.py",
    # the offline generation runner: visible_part (reply rule) for the client, render_prompts for server_parity.py
    "run_gen_student.py": "methods_train/baseline/run_gen_student.py",
    # NC rebuild: claim units from JATS XML (casestudy pipeline). csguard.py is NOT vendored: shim.py stubs it (see README_EVAL)
    "units.py": "casestudy/code/units.py",
    "textutil.py": "casestudy/code/textutil.py",
    "aliases.py": "casestudy/code/aliases.py",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    check = sys.argv[1:] == ["--check"]
    bad = 0
    lines = []
    VENDOR.mkdir(parents=True, exist_ok=True)
    for name, rel in FILES.items():
        src, dst = AL / rel, VENDOR / name
        assert "final" not in str(src) and "/sealed/" not in str(src), src
        if check:
            same = dst.exists() and sha(src) == sha(dst)
            bad += not same
            print(("ok   " if same else "DIFF ") + name)
            continue
        shutil.copyfile(src, dst)
        assert sha(src) == sha(dst)
        lines.append(f"{sha(dst)}  {name}  assay_lab/{rel}")
    if check:
        raise SystemExit(1 if bad else 0)
    (VENDOR / "VENDOR.sha256").write_text("# sha256  vendored-file  origin (byte-identical copy)\n" + "\n".join(lines) + "\n")
    print(f"vendored {len(lines)} files -> {VENDOR}")


if __name__ == "__main__":
    main()
