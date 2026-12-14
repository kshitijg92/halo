"""Build eval/vendor/ from the frozen Methods files so the eval family is self-contained in the public entry. CPU, stdlib.
- rule_m.py, prompt_extract.txt, prompt_bind.txt: byte-identical copies (sha256 recorded and checked).
- parse_m.py: the frozen parser with exactly two lines changed, because it hardcodes a local sys.path and imports norm from
  common_m: the sys.path line is removed and `from common_m import norm` becomes `from textnorm_m import norm`.
- textnorm_m.py: norm() and its two translation tables copied verbatim from gateA_methods/common_m.py.
VENDOR.json records every source and output sha256. equivalence_test() compares vendored and frozen parse/quote functions.
Usage: python3 -I -B make_vendor.py [check]"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
GM = Path("/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
MD = Path("/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
COPIES = {"rule_m.py": GM / "rule_m.py", "prompt_extract.txt": GM / "prompt_extract.txt", "prompt_bind.txt": MD / "prompt_bind.txt",
          "prompt_direct.txt": GM / "prompt_direct.txt", "rubric.txt": GM / "rubric.txt"}
SYS_LINE = 'sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")\n'
IMPORT_LINE = "from common_m import norm  # noqa: E402\n"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build():
    rec = {"copies": {}, "adapted": {}}
    for name, src in COPIES.items():
        b = src.read_bytes()
        (HERE / name).write_bytes(b)
        rec["copies"][name] = {"source": str(src), "sha256": sha(b)}
    p = (GM / "parse_m.py").read_text(encoding="utf-8")
    assert p.count(SYS_LINE) == 1 and p.count(IMPORT_LINE) == 1
    v = p.replace(SYS_LINE, "").replace(IMPORT_LINE, "from textnorm_m import norm  # noqa: E402  (vendored: was common_m)\n")
    (HERE / "parse_m.py").write_text(v, encoding="utf-8")
    rec["adapted"]["parse_m.py"] = {"source": str(GM / "parse_m.py"), "source_sha256": sha(p.encode()), "sha256": sha(v.encode()),
                                     "changes": ["removed the hardcoded sys.path line", "norm imported from textnorm_m instead of common_m"]}
    c = (GM / "common_m.py").read_text(encoding="utf-8")
    m = re.search(r"(HYPH = .*?\n)(SP = .*?\n)\n\ndef norm\(s\):\n(.*?\n)(.*?\n)", c, re.S)
    assert m, "norm() block not found in common_m.py"
    t = ('"""norm() copied verbatim from gateA_methods/common_m.py (whitespace / hyphen / micro-sign normalisation)."""\nimport re\n\n'
         + m.group(1) + m.group(2) + "\n\ndef norm(s):\n" + m.group(3) + m.group(4))
    (HERE / "textnorm_m.py").write_text(t, encoding="utf-8")
    rec["adapted"]["textnorm_m.py"] = {"source": str(GM / "common_m.py"), "source_sha256": sha(c.encode()), "sha256": sha(t.encode())}
    (HERE / "VENDOR.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def equivalence_test():
    """Vendored parse_direct / parse_extract / quote_verbatim / norm agree with the frozen ones on a fixed reply corpus and on
    every real Methods-test and dev input text (inputs only, no labels)."""
    import importlib.util  # noqa: PLC0415

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    sys.path.insert(0, str(HERE))
    vend = load("parse_m_vendored", HERE / "parse_m.py")
    sys.path.insert(0, str(GM))
    orig = load("parse_m_frozen", GM / "parse_m.py")
    import common_m  # noqa: PLC0415
    import textnorm_m  # noqa: PLC0415
    replies = ['{"scope": "out_of_scope", "reason": "exposure_out_of_range", "quote": "for 5 days"}', "", "nope", '{"scope": ',
               '```json\n{"scope": "In scope", "reason": "x", "quote": ""}\n```', '{"exposure_hours": {"value": "3 days", "quote": "x"}}',
               json.dumps({f: {"value": "not stated", "quote": ""} for f in orig.FIELDS}),
               json.dumps(dict({f: {"value": "not stated", "quote": ""} for f in orig.FIELDS}, exposure_hours={"value": [24, "48 h"], "quote": "q"})),
               json.dumps(dict({f: {"value": "not stated", "quote": ""} for f in orig.FIELDS}, readout={"value": "MTT", "quote": ""}))]
    n = 0
    for r in replies:
        assert vend.parse_direct(r) == orig.parse_direct(r), r
        assert vend.parse_extract(r) == orig.parse_extract(r), r
        n += 2
    texts = []
    for p in (GM / "inputs_methods.jsonl", MD / "inputs_dev.jsonl", MD / "inputs_ext.jsonl"):
        for x in p.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                texts.append(d["claim_text"] + "\n" + d["paper_text"])
    for t in texts:
        assert textnorm_m.norm(t) == common_m.norm(t)
        for q in (t[100:160], t[-80:-20], t[100:160] + " xyz", "", "   "):
            assert vend.quote_verbatim(q, t) == orig.quote_verbatim(q, t)
            n += 1
    return {"checks": n, "texts": len(texts)}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        rec = json.loads((HERE / "VENDOR.json").read_text())
        for name, r in rec["copies"].items():
            assert sha((HERE / name).read_bytes()) == r["sha256"] == sha(Path(r["source"]).read_bytes()), name
        for name, r in rec["adapted"].items():
            assert sha((HERE / name).read_bytes()) == r["sha256"], name
            assert sha(Path(r["source"]).read_bytes()) == r["source_sha256"], f"frozen source of {name} changed"
        print(json.dumps(equivalence_test()))
        print("vendor check ok")
    else:
        print(json.dumps(build(), indent=1))
        print(json.dumps(equivalence_test()))
        print("vendor built; equivalence ok")
