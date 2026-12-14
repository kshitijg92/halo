"""Structural validator for V3 episode files. Usage: python3 -I -B contract/validate.py FILE.jsonl [...]
Exit 0 if every record is valid and episode_ids are unique across the given files."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import guard  # noqa: E402

guard.install()
SCHEMA = json.loads((HERE / "schema.json").read_text())
AXES = ("claim_type", "operator", "verdict", "schema_id", "column_order", "column_order_class", "n_rows",
        "plan_shape", "n_actions", "nulls", "wording_pool")


def validate_episode(ep) -> list:
    if not isinstance(ep, dict):
        return ["record is not an object"]
    errs = [f"missing {k}" for k in SCHEMA["required"] if k not in ep]
    if errs:
        return errs
    if ep["family"] not in SCHEMA["families"]:
        errs.append(f"bad family {ep['family']!r}")
    if ep["split"] not in ("train", "ho_open", "ho_sealed"):
        errs.append(f"bad split {ep['split']!r}")
    if not isinstance(ep["env"], str) or "@" not in ep["env"]:
        errs.append("env must be name@sha")
    if not isinstance(ep["units"], list) or not all(isinstance(u, dict) and "type" in u and "value" in u for u in ep["units"]):
        errs.append("units must be a list of {type, value}")
    for k in ("public", "hidden", "claim_spec", "axes", "oracle", "generator"):
        if not isinstance(ep[k], dict):
            errs.append(f"{k} must be an object")
    if isinstance(ep.get("axes"), dict):
        errs += [f"axes missing {a}" for a in AXES if a not in ep["axes"]]
        if ep["axes"].get("verdict") not in ("supported", "refuted", "unresolved"):
            errs.append("axes.verdict invalid")
        if ep["split"] == "train" and ep["axes"].get("column_order_class") != "train":
            errs.append("train episode uses a held-out column order")
        if ep["split"] == "train" and ep["axes"].get("wording_pool") == "eval":
            errs.append("train episode uses eval-pool wording")
    if isinstance(ep.get("oracle"), dict) and ep["oracle"].get("strict") is not True:
        errs.append("oracle.strict is not true")
    if not isinstance(ep["trajectory"], list) or not ep["trajectory"] or \
            not isinstance(ep["trajectory"][-1], dict) or ep["trajectory"][-1].get("action") != "verdict":
        errs.append("trajectory must end with a verdict action")
    if ep["render"] not in ("train_wording", "eval_wording", "placeholder"):
        errs.append("bad render")
    if isinstance(ep.get("generator"), dict):
        errs += [f"generator missing {k}" for k in ("name", "seed", "code_sha256") if k not in ep["generator"]]
    return errs


def main(paths) -> int:
    seen, bad, n = set(), 0, 0
    for path in paths:
        for i, line in enumerate(Path(path).read_text().splitlines(), 1):
            n += 1
            try:
                ep = json.loads(line)
            except ValueError:
                print(f"{path}:{i}: not JSON"); bad += 1; continue
            errs = validate_episode(ep)
            eid = ep.get("episode_id") if isinstance(ep, dict) else None
            if eid in seen:
                errs.append(f"duplicate episode_id {eid}")
            seen.add(eid)
            if errs:
                bad += 1
                if bad <= 20:
                    print(f"{path}:{i}: " + "; ".join(errs))
    print(json.dumps({"records": n, "invalid": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
