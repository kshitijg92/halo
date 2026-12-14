"""Reply parsing for the dev prompt test (PREREG_DEV.md). Direct and extract replies use ../gateA_methods/parse_m.py unchanged.
The bind reply is parsed by parse_m.parse_extract unchanged (the seven protocol fields sit at the top level of the same JSON
object) plus the 'experiment' object, which is recorded but never decides and is never a retry trigger:
  parse_bind(visible) -> ("ok", {field: value, ..., "_quotes": {...}, "_experiment": {location, assay, quote} | None}) | (kind, msg)
No labels."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import parse_m as PM  # noqa: E402  (unchanged)

RETRY_KINDS = PM.RETRY_KINDS


def _s(v):
    return v if isinstance(v, str) else ("" if v is None else json.dumps(v, ensure_ascii=False))


def parse_bind(visible):
    k = PM.parse_extract(visible)
    if k[0] != "ok":
        return k
    d = k[1]
    exp = None
    for o in reversed(PM.json_objects(visible)):
        if isinstance(o.get("experiment"), dict):
            e = o["experiment"]
            exp = {"location": _s(e.get("location")), "assay": _s(e.get("assay")), "quote": _s(e.get("quote"))}
            break
    d["_experiment"] = exp
    return ("ok", d)


def parse(task, visible):
    if task == "scope_direct":
        return PM.parse_direct(visible)
    if task == "scope_extract":
        return PM.parse_extract(visible)
    if task == "scope_bind":
        return parse_bind(visible)
    raise ValueError(task)


def _selftest():
    fields = {"exposure_hours": {"value": 72, "quote": "for 72 h"}, "exposure_mode": {"value": "continuous", "quote": ""},
              "readout": {"value": "growth_viability", "quote": "MTT"}, "assay_format": {"value": "not stated", "quote": ""},
              "cell_modification": {"value": "resistant_subline", "quote": "A2780cis"},
              "data_origin": {"value": "measured_here", "quote": ""}, "treatment": {"value": "single_free_drug", "quote": ""}}
    rep = json.dumps(dict({"experiment": {"location": "Table 2", "assay": "MTT, 72 h", "quote": "IC50 values (Table 2)"}}, **fields))
    k, d = parse_bind("<think>x</think>" + rep)
    assert k == "ok" and d["cell_modification"] == "resistant_subline" and d["_experiment"]["location"] == "Table 2", d
    k, d = parse_bind(json.dumps(fields))  # experiment missing: still a readable decision
    assert k == "ok" and d["_experiment"] is None
    k, d = parse_bind(json.dumps({"experiment": {"location": "x"}}) + "\n" + json.dumps(fields))  # two objects
    assert k == "ok" and d["_experiment"]["location"] == "x"
    assert parse_bind(json.dumps({"experiment": {"location": "x"}}))[0] == "schema"
    assert parse_bind("")[0] == "empty"
    bad = dict(fields, readout={"value": "MTT", "quote": ""})
    assert parse_bind(json.dumps(bad))[0] == "schema"
    print("parse_dev selftest ok")


if __name__ == "__main__":
    _selftest()
