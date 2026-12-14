"""The fixed extract + rule decision (PREREG_METHODS.md). Pure function of the parsed protocol fields; no model, no labels.
Fields (parse_m.parse_extract output): exposure_hours (float | [floats] | 'not stated'), exposure_mode, readout, assay_format,
cell_modification, data_origin, treatment (normalised enum strings). Each failing check adds one reason code (same codes as the
direct arm). scope = out_of_scope iff at least one reason. 'not stated' never fails a check (rubric default)."""
import sys
sys.dont_write_bytecode = True

OUT_VALUES = {
    "readout": ({"clonogenic_colony", "apoptosis_death_stain", "other_non_growth"}, "readout_not_growth"),
    "assay_format": ({"3d_spheroid_organoid", "soft_agar_or_methylcellulose", "in_vivo_or_explant"}, "not_2d_culture"),
    "cell_modification": ({"resistant_subline", "engineered", "knockdown_knockout"}, "modified_or_derived_line"),
    "treatment": ({"combination_or_pretreatment", "irradiation", "modified_formulation", "different_compound"}, "not_single_agent"),
    "data_origin": ({"cited", "public_database"}, "cited_not_measured"),
}
LO, HI = 24.0, 96.0


def exposure_fails(h):
    """A single number fails outside [24, 96] h. A list fails only if no element lies in [24, 96] (rubric default: several
    time points, number not tied to one, at least one in range -> met). 'not stated' never fails."""
    if isinstance(h, (int, float)):
        return not (LO <= h <= HI)
    if isinstance(h, list) and h:
        return not any(LO <= x <= HI for x in h)
    return False


def decide(f):
    reasons = []
    if exposure_fails(f["exposure_hours"]):
        reasons.append("exposure_out_of_range")
    for field, (bad, code) in OUT_VALUES.items():
        if f[field] in bad:
            reasons.append(code)
    return ("out_of_scope" if reasons else "in_scope"), reasons


def _selftest():
    base = {"exposure_hours": 72.0, "exposure_mode": "continuous", "readout": "growth_viability", "assay_format": "2d_culture",
            "cell_modification": "parental", "data_origin": "measured_here", "treatment": "single_free_drug"}
    assert decide(base) == ("in_scope", [])
    ns = {k: "not stated" for k in base}
    assert decide(ns) == ("in_scope", [])
    for h, exp in [(24.0, "in_scope"), (96.0, "in_scope"), (23.9, "out_of_scope"), (120.0, "out_of_scope"), (12.0, "out_of_scope"),
                   ([12.0, 72.0], "in_scope"), ([120.0, 144.0], "out_of_scope"), ([], "in_scope")]:
        assert decide(dict(base, exposure_hours=h))[0] == exp, h
    for field, (bad, code) in OUT_VALUES.items():
        for v in bad:
            assert decide(dict(base, **{field: v})) == ("out_of_scope", [code]), (field, v)
    assert decide(dict(base, exposure_mode="pulse_then_drug_free"))[0] == "in_scope"  # mode alone never decides
    print("rule_m selftest ok")


if __name__ == "__main__":
    _selftest()
