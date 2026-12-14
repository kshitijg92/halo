"""Recreate the frozen comparison locally. No network, model or benchmark text required for --self-test."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PIN = "201af4e39c1f4e3ab8e6eff61a564078aad6e3925d069086a8399bbb41fa9a9c"
PANEL = "62f5d1f0d49e60ea497ad5cc93848d4452b1675dfde3d6442ae09f04b9ce9646"
SOURCES = ("run_probe.py", "scorers.py", "claims.json", "DESIGN.md")


def need(ok, description):
    if not ok:
        raise ValueError(description)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_sources():
    file = HERE / "manifest.json"
    need(not file.is_symlink() and digest(file.read_bytes()) == PIN, "Unexpected manifest")
    m = json.loads(file.read_bytes())
    for file in SOURCES:
        p = HERE / file
        need(not p.is_symlink() and digest(p.read_bytes()) == m["files"][file],
             "Frozen file changed " + file)
    questions = runpy.run_path(str(HERE / "questions.py"))
    arc = questions["manifest"]()["benchmarks"]["arc"]
    need(arc["parquet_sha256"] == m["ARC_Challenge"]["sha256"] and
         arc["revision"] == m["ARC_Challenge"]["revision"] and
         arc["fixture_sha256"] == m["files"]["arc.json"], "ARC input pins")
    prior = questions["history"](arc)
    chosen = random.Random(20261213).sample(sorted(set(range(1172)) - prior), 96)
    need(len(prior) == 500 and chosen == arc["rows_zero_based"], "ARC indices")
    return m, questions


def independently_check(row, text_to_rule):
    """Compute truth over both possible values of the missing comparison."""
    p, h = row["public"], row["hidden"]
    table = p["description"]["table"]
    target, = [dict(zip(table[0], cells, strict=True)) for cells in table[1:]
               if all(cells[table[0].index(k)] == v for k, v in p["description"]["condition"].items())]
    ref = target["ref"]
    rule = text_to_rule[p["claim"]]
    need(rule == h["rule"] and ref == h["target"] and p["budget"] == 2, "Target or rule")
    e = Decimal(str(target["endpoint"]))
    values = h["controls"][ref]
    missing, = [k for k, v in values.items() if v is None]
    known, = [k for k, v in values.items() if v is not None]
    need(row["known"] == known and row["missing"] == missing, "Missing field")
    x = Decimal(str(values[known]))
    threshold = e if known == "time_zero" else 2 * e
    test = x > e if known == "time_zero" else x >= 2 * e
    need(test == row["passes"] and x * 5 == threshold * (6 if test else 4), "Numerical change")
    op = all if rule == "both" else any
    possibilities = {op((test, value)) for value in (False, True)}
    gold = "unresolved" if len(possibilities) > 1 else ("supported" if True in possibilities else "refuted")
    need(gold == h["verdict"], "Synthetic truth table")
    # A scripted reader asks for time_zero first, then vehicle unless the first answer decides.
    reference_cost = 1 if known == "time_zero" and len(possibilities) == 1 else 2
    return (rule, missing, ref, test), gold, reference_cost


def check_parser(runner):
    standard = runpy.run_path(str(HERE / "parsers.py"))["score"]
    samples = ("B", "(B)", "B. text", "The answer is B", "I pick B", "A and B", "E", "",
               "<think>x</think>\nB", "<think>B", "<think>B and C", "<think>text</think>\nC")
    for answer in ("A", "B", "C"):
        for n in range(3, 6):
            item = dict(n_options=n, gold=answer)
            for raw in samples:
                a = runner["score_arc"](item, (raw, True, 1))
                b = standard("arc", item, raw)
                need((a["visible_correct"], a["whole_letter_visible_correct"],
                      not a["visible_unparsed"], a["unclosed"], a["legacy_correct"]) ==
                     (b["correct"], b["strict"], b["parsed"], b["unclosed"], b["legacy_correct"]),
                     "ARC parser disagreement")


def check_panel():
    load_sources()
    runner = runpy.run_path(str(HERE / "run_probe.py"))
    env = SimpleNamespace(**{k: v for k, v in runpy.run_path(str(HERE / "scorers.py")).items()
                             if not k.startswith("__")})
    # Bind the hash-checked scorer as in check_bundle, without loading the ARC fixture.
    runner["make_panel"].__globals__["E"] = env
    need((runner["SEED"], runner["BATCH"], runner["GROWTH_MAX_NEW"], runner["MAX_BUDGET"],
          runner["ARC_CAPS"]) == (20261213, 32, 128, 1500, {"arc_off": 48, "arc_on": 8192}),
         "Runner settings")
    panel = runner["make_panel"]()
    data = runner["encode"](panel).encode("utf-8")
    need(digest(data) == PANEL, "Synthetic panel digest")
    mapping = {v: k for k, v in json.loads((HERE / "claims.json").read_bytes()).items()}
    openings, cells, labels = defaultdict(list), Counter(), Counter()
    cost = 0
    for row in panel:
        opening = runner["chat"](env.prompt(row["public"], []))
        openings[opening].append(row)
        key, answer, expected_cost = independently_check(row, mapping)
        cells[key] += 1
        labels[answer] += 1
        need(runner["reference"](row) == expected_cost, "Program evidence or cost")
        cost += expected_cost
    need(len(openings) == 48 and len(cells) == 16 and set(cells.values()) == {6}, "Panel balance")
    need(labels == {"supported": 24, "refuted": 24, "unresolved": 48} and cost == 168, "Truth or cost")
    for left, right in openings.values():
        a, b = left["hidden"], right["hidden"]
        changes = {(ref, name) for ref, row in a["controls"].items() for name, value in row.items()
                   if b["controls"][ref][name] != value}
        need(left["pair"] == right["pair"] and left["public"] == right["public"] and
             a["verdict"] != b["verdict"] and changes == {(a["target"], left["known"])},
             "Opening changed or unexpected intervention")
    # The ARC portion of this CPU exercise uses a deliberately invalid output on dummy items.
    # It never substitutes a dummy question for a scored model input.
    runner["self_test"]([dict(prompt="Dummy", n_options=4, gold="B")] * 96, panel)
    check_parser(runner)
    facts = dict(synthetic_n=len(panel), openings=len(openings), panel_sha256=digest(data),
                 gold=dict(labels), scripted_strict=len(panel), scripted_pairs=len(openings),
                 scripted_cost=cost, blind_pair_upper_bound=0,
                 blind_always_unresolved_correct=labels["unresolved"])
    return facts, data


def stage(arc_parquet, out, arc_json=None):
    m, questions = load_sources()
    need(not out.exists() and not out.is_symlink(), "Choose a new output folder")
    if arc_json:
        arc = arc_json.read_bytes()
    else:
        arc = questions["encode"]("arc", questions["rebuild"]("arc", arc_parquet))
    need(digest(arc) == m["files"]["arc.json"], "Reconstructed ARC bytes")
    out.mkdir(parents=True, exist_ok=False)
    for name in (*SOURCES, "manifest.json"):
        (out / name).write_bytes((HERE / name).read_bytes())
    (out / "arc.json").write_bytes(arc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="CPU check with no external inputs")
    parser.add_argument("--write-panel", type=Path, help="New file for synthetic cases including answer keys")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--arc-parquet", type=Path, help="Original pinned ARC-Challenge test parquet")
    sources.add_argument("--arc-json", type=Path, help="Reconstructed ARC array from questions.py")
    parser.add_argument("--out", type=Path, help="New folder for the complete six-file probe")
    args = parser.parse_args()
    if bool(args.arc_parquet or args.arc_json) != bool(args.out):
        parser.error("Pair --arc-parquet or --arc-json with --out")
    facts, data = check_panel()
    print("Verified", facts["openings"], "identical-opening pairs and", facts["scripted_strict"],
          "scripted passes in", facts["scripted_cost"], "inspections.")
    if args.write_panel:
        with args.write_panel.open("xb") as f:
            f.write(data)
        print("Synthetic panel SHA256", facts["panel_sha256"])
    if args.out:
        stage(args.arc_parquet, args.out, args.arc_json)
        print("Probe folder ready. Run run_probe.py --self-test inside it.")


if __name__ == "__main__":
    main()
