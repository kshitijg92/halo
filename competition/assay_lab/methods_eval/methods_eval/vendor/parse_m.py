"""Reply parsing for the Methods-scope arms (PREREG_METHODS.md). Only the visible reply is parsed (Qwen3: text after </think>;
Baseten: message.content). No labels.
  parse_direct(visible)  -> ("ok", {"scope", "reason", "quote"}) | (kind, msg)
  parse_extract(visible) -> ("ok", {field: value, ..., "_quotes": {field: quote}}) | (kind, msg)
kinds that mean 'no decision can be read' (the only retry trigger): empty, no_json, bad_json, schema.
An unknown direct-arm reason code with a valid scope is kept (reason 'invalid_reason'); it is not a retry trigger.
quote_verbatim(quote, text): whitespace/hyphen/micro-sign-normalised substring test (reported, never used to decide)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import re  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
from common_m import norm  # noqa: E402

RETRY_KINDS = {"empty", "no_json", "bad_json", "schema"}
SCOPES = {"in_scope", "out_of_scope"}
REASONS = {"meets_all_rules", "exposure_out_of_range", "readout_not_growth", "not_2d_culture", "modified_or_derived_line",
           "not_single_agent", "cited_not_measured"}
ENUMS = {
    "exposure_mode": {"continuous", "pulse_then_drug_free"},
    "readout": {"growth_viability", "clonogenic_colony", "apoptosis_death_stain", "other_non_growth"},
    "assay_format": {"2d_culture", "3d_spheroid_organoid", "soft_agar_or_methylcellulose", "in_vivo_or_explant"},
    "cell_modification": {"parental", "resistant_subline", "engineered", "knockdown_knockout"},
    "data_origin": {"measured_here", "cited", "public_database"},
    "treatment": {"single_free_drug", "combination_or_pretreatment", "irradiation", "modified_formulation", "different_compound"},
}
FIELDS = ["exposure_hours"] + list(ENUMS)
NOT_STATED = {"not_stated", "notstated", "not_given", "unknown", "none", "null", "n/a", "na", ""}


def canon(s):
    return re.sub(r"[\s\-]+", "_", str(s).strip().lower()).strip("_")


def json_objects(text):
    """All top-level-parsable JSON objects in text (code fences stripped), in order of appearance."""
    t = re.sub(r"```(?:json)?", " ", text or "")
    out, i = [], 0
    dec = json.JSONDecoder()
    while True:
        k = t.find("{", i)
        if k < 0:
            break
        try:
            obj, end = dec.raw_decode(t, k)
            if isinstance(obj, dict):
                out.append(obj)
            i = end
        except ValueError:
            i = k + 1
    return out


def _pick(text, key):
    objs = json_objects(text)
    if not (text or "").strip():
        return None, ("empty", "the reply was empty")
    with_key = [o for o in objs if key in o]
    if with_key:
        return with_key[-1], None
    if objs:
        return None, ("schema", f"the JSON object had no \"{key}\" field")
    return None, ("bad_json" if "{" in (text or "") else "no_json",
                  "the JSON could not be parsed" if "{" in (text or "") else "it contained no JSON object")


def parse_direct(visible):
    o, err = _pick(visible, "scope")
    if err:
        return err
    sc = canon(o.get("scope"))
    if sc not in SCOPES:
        return ("schema", "\"scope\" must be \"in_scope\" or \"out_of_scope\"")
    rs = canon(o.get("reason", ""))
    q = o.get("quote", "")
    return ("ok", {"scope": sc, "reason": rs if rs in REASONS else "invalid_reason", "reason_raw": str(o.get("reason", ""))[:80],
                   "quote": q if isinstance(q, str) else json.dumps(q, ensure_ascii=False)})


def _hours(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours)?", s)
        if m:
            return float(m.group(1))
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(d|day|days)", s)
        if m:
            return float(m.group(1)) * 24
    return None


def parse_extract(visible):
    o, err = _pick(visible, "exposure_hours")
    if err:
        return err
    out, quotes, bad = {}, {}, []
    for f in FIELDS:
        if f not in o:
            bad.append(f)
            continue
        x = o[f]
        if isinstance(x, dict):
            v, q = x.get("value"), x.get("quote", "")
        else:
            v, q = x, ""
        quotes[f] = q if isinstance(q, str) else json.dumps(q, ensure_ascii=False)
        if f == "exposure_hours":
            if v is None or (isinstance(v, str) and canon(v) in NOT_STATED):
                out[f] = "not stated"
            elif isinstance(v, list):
                hs = [_hours(y) for y in v]
                if not hs or any(h is None for h in hs):
                    bad.append(f)
                else:
                    out[f] = hs if len(hs) > 1 else hs[0]
            else:
                h = _hours(v)
                if h is None:
                    bad.append(f)
                else:
                    out[f] = h
        else:
            cv = "not stated" if v is None or canon(v) in NOT_STATED else canon(v)
            if cv != "not stated" and cv not in ENUMS[f]:
                bad.append(f)
            else:
                out[f] = cv
    if bad:
        return ("schema", "a required field was missing or had a value outside the allowed list: " + ", ".join(bad))
    out["_quotes"] = quotes
    return ("ok", out)


def quote_verbatim(quote, text):
    if not isinstance(quote, str) or not quote.strip():
        return None  # nothing quoted
    q = norm(quote).strip(" .\"'")
    q = re.sub(r"^\.\.\.|\.\.\.$", "", q).strip()
    if not q:
        return None
    return q in norm(text)


def _selftest():
    assert parse_direct('{"scope": "out_of_scope", "reason": "exposure_out_of_range", "quote": "for 5 days"}')[0] == "ok"
    k, d = parse_direct('blah ```json\n{"scope": "In scope", "reason": "meets all rules", "quote": ""}\n```')
    assert k == "ok" and d["scope"] == "in_scope" and d["reason"] == "meets_all_rules", d
    assert parse_direct('{"scope": "maybe"}')[0] == "schema"
    assert parse_direct("")[0] == "empty"
    assert parse_direct("I think it is in scope")[0] == "no_json"
    assert parse_direct('{"scope": "in_scope", ')[0] == "bad_json"
    assert parse_direct('{"scope": "in_scope", "reason": "other"}')[1]["reason"] == "invalid_reason"
    good = {"exposure_hours": {"value": "3 days", "quote": "x"}, "exposure_mode": {"value": "continuous", "quote": ""},
            "readout": {"value": "growth viability", "quote": ""}, "assay_format": {"value": "not stated", "quote": ""},
            "cell_modification": {"value": "parental", "quote": ""}, "data_origin": {"value": "measured-here", "quote": ""},
            "treatment": {"value": "single_free_drug", "quote": ""}}
    k, d = parse_extract(json.dumps(good))
    assert k == "ok" and d["exposure_hours"] == 72.0 and d["readout"] == "growth_viability" and d["data_origin"] == "measured_here", d
    k, d = parse_extract(json.dumps(dict(good, exposure_hours={"value": [24, "48 h", 72], "quote": ""})))
    assert k == "ok" and d["exposure_hours"] == [24.0, 48.0, 72.0]
    k, d = parse_extract(json.dumps(dict(good, exposure_hours={"value": None, "quote": ""})))
    assert k == "ok" and d["exposure_hours"] == "not stated"
    assert parse_extract(json.dumps(dict(good, readout={"value": "MTT", "quote": ""})))[0] == "schema"
    bad = dict(good)
    bad.pop("treatment")
    assert parse_extract(json.dumps(bad))[0] == "schema"
    assert quote_verbatim("for  5 days", "incubation for 5 days.") is True
    assert quote_verbatim("for 6 days", "incubation for 5 days.") is False
    assert quote_verbatim("", "x") is None
    print("parse_m selftest ok")


if __name__ == "__main__":
    _selftest()
