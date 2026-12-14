"""Rebuild the private question payload from local public source files. No network or inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import runpy

ROOT = Path(__file__).resolve().parent
DRAW = 13032612
LETTERS = "ABCDE"
SUBJECTS = ("abstract_algebra", "astronomy", "conceptual_physics", "elementary_mathematics",
            "formal_logic", "high_school_macroeconomics", "high_school_microeconomics",
            "professional_accounting")
CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
# Scope these public general probes to non-biological topics. This filter is fixed before decoding.
EXCLUDE = re.compile(
    r"\b(?:bio\w*|cell\w*|gene\w*|genetic\w*|living|organi\w*|organ\w*|plant\w*|tree\w*|"
    r"anim\w*|fish\w*|species|breed\w*|tissue\w*|blood\w*|seed\w*|forest\w*|bacter\w*|"
    r"vir\w*|disease\w*|heal\w*|nutri\w*|weighing|digest\w*|child\w*|body|heart\w*|"
    r"hormone\w*|brain\w*|lung\w*|nerve\w*|human\w*|anatom\w*|sex\w*|diet\w*|skin\w*|"
    r"evol\w*|adapt\w*|muta\w*|chromosom\w*|fossil\w*|reproduc\w*|offsp\w*|extinct\w*|"
    r"mammal\w*|living\w*|mineralization|trait\w*|inherit\w*|life|alive|died|dead|grown?|"
    r"grow\w*|prey|carnivor\w*|predator\w*|ecosyst\w*|habitat\w*|root\w*|leaf|leaves|"
    r"fmri|mri|dinosaur\w*|microscop\w*|danger\w*|chicken\w*|pet\w*|horses?|bush\w*|lungs?|"
    r"cats?|dogs?|germs?|tick\w*|eyes?|blood\w*|bolus|food|blood|treat\w*|shellfish|dairy|"
    r"microb\w*|insect\w*|fur|feather\w*|animal\w*|grass\w*|herb\w*|bird\w*|develop\w*|"
    r"photosynth\w*|pollen\w*|photosyst\w*|respir\w*|food\w*|trop\w*|veget\w*|"
    r"chem\w*|acid\w*|poison\w*|drug\w*|toxi\w*|dna|rna|protein\w*|enzyme\w*|immune\w*|"
    r"crop\w*|fung\w*|yeast\w*|farm\w*|frog\w*|nurser\w*|egg\w*|eat\w*|milk\w*|"
    r"breath\w*|bee\w*|deer|rabbit\w*|lizard\w*|whale\w*|mouse|mice|pesticide\w*|"
    r"medic\w*|doct\w*|infect\w*|medical\w*|patient\w*|hospital\w*|symptom\w*|weight|"
    r"cancer\w*|fat|bmi|calor\w*|fitness|exercise\w*|pregnan\w*|vaccin\w*|allerg\w*|"
    r"gun\w*|shoot\w*|rifle\w*|weapon\w*|bullet\w*|launch\w*|warf\w*|war|bomb\w*|"
    r"firearm\w*|pistol\w*|projectile\w*|kill\w*|explos\w*|missile\w*|blast\w*|"
    r"password\w*|credential\w*|hack\w*|vulnerab\w*|attack\w*|authenticat\w*|secur\w*|"
    r"crypto\w*|codebase\w*|network\w*|execut\w*|token\w*|delet\w*|shell\w*)\b|"
    r"@|://|<\|im_|[^\s]+\.(?:org|net|com)\b|[0-9]{7,}",
    re.I)
PHYSICAL = re.compile(
    r"\b(?:space|magnet\w*|moon\w*|orbit\w*|planet\w*|eclipse\w*|stars?|solar|light|"
    r"sun\w*|energy|wave\w*|motion|grav\w*|force\w*|mass|electri\w*|sound|speed|"
    r"distance|measure\w*|heat\w*|friction|melt\w*|ice|weather|cloud\w*|landform\w*|"
    r"water\w*|rock\w*|erosion|ocean\w*|rain\w*|wind\w*|earth\w*|machine\w*|"
    r"tempera\w*|geolog\w*|erupt\w*|volcan\w*|electron\w*|geograph\w*|surface)\b", re.I)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def encoded(x):
    return (json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checked(path, digest):
    need(path.is_file() and sha256(path.read_bytes()).hexdigest() == digest,
         "source hash mismatch " + path.name)
    return path


def normalized(s):
    return " ".join(s.casefold().split())


def eligible(s):
    return not EXCLUDE.search(s.replace("_", " ").replace("\\n", " "))


def format_row(task, r):
    question = r["question"].strip()
    if task == "gsm8k":
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        need(re.fullmatch(r"-?\d+(\.\d+)?", gold), "number")
        return dict(prompt=question + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                    gold=gold)
    if task == "mmlu":
        options = list(r["choices"])
        need(len(options) == 4 and r["answer"] in range(4), "MMLU choices")
        gold = LETTERS[r["answer"]]
        question = ("The following is a multiple choice question about "
                    + r["subject"].replace("_", " ") + ".\n\n" + question)
    elif task == "arc":
        options, labels = list(r["choices"]["text"]), list(r["choices"]["label"])
        need(3 <= len(labels) == len(options) <= 5 and r["answerKey"] in labels, "ARC choices")
        gold = LETTERS[labels.index(r["answerKey"])]
    else:
        raise ValueError("unknown benchmark")
    opts = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    valid = LETTERS[:len(options)]
    valid = ", ".join(valid[:-1]) + " or " + valid[-1]
    prompt = f"{question}\n\n{opts}\n\nAnswer with only the letter ({valid}) of the correct option."
    return dict(prompt=prompt, gold=gold, n_options=len(options))


def questions(folder, spec, task):
    import pyarrow.parquet as pq
    raw = folder / spec["repo"].replace("/", "__") / spec["file"]
    table = pq.read_table(checked(raw, spec["sha256"]))
    n = table.num_rows
    need(n == spec["n"], "unexpected parquet length")
    universe = set(range(n))
    used = set(random.Random(20261204).sample(range(n), 400))
    used.update(random.Random(20261205).sample(sorted(universe - used), spec["smoke"]))
    used.update(spec["previous_96"])
    need(len(used) == 496 + spec["smoke"], "history")
    subjects = table["subject"].to_pylist() if task == "mmlu" else [task] * n
    choices = SUBJECTS if task == "mmlu" else [task]
    indices = [i for i, s in enumerate(subjects) if s in choices]
    records = {}
    for i, row in zip(indices, table.take(indices).to_pylist(), strict=True):
        record = format_row(task, row)
        text = record["prompt"]
        if eligible(text) and (task != "arc" or PHYSICAL.search(text)):
            records[i] = record
    seen = {normalized(r["prompt"]) for i, r in records.items() if i in used}
    pools = {s: [] for s in choices}
    for i, record in records.items():
        key = normalized(record["prompt"])
        if i in used or key in seen:
            continue
        seen.add(key)
        pools[subjects[i]].append(i)
    rng = random.Random(DRAW)
    size = 16 if task == "mmlu" else 96
    print(task, "eligible by stratum", [len(v) for v in pools.values()])
    selected = [i for pool in pools.values() for i in rng.sample(pool, size)]
    rng.shuffle(selected)
    need(len(set(selected)) == len(selected) and not used.intersection(selected), "selection")
    return [records[i] for i in selected], selected


def bfcl(folder, spec):
    def load(p, sha):
        return [json.loads(z) for z in checked(p, sha).read_bytes().splitlines() if z.strip()]

    rng = random.Random(DRAW)
    excluded = set(spec["excluded_name_matches"])
    results, indices, encountered, seen = [], [], set(), set()
    for cat in CATEGORIES:
        meta = spec["categories"][cat]
        raw = folder / meta["file"]
        requests = load(raw, meta["file_sha256"])
        answers = (load(folder / "possible_answer" / meta["file"], meta["answer_file_sha256"])
                   if cat != "irrelevance" else [None] * len(requests))
        n = len(requests)
        need(n == len(answers) == meta["source_rows"], "BFCL count")
        original = set(random.Random(20261204).sample(range(n), meta["subset_size"]))
        remaining = sorted(set(range(n)) - original)
        smoke = set(random.Random(20261205).sample(remaining, meta["smoke_size"]))
        k = 100 if cat == "irrelevance" else 70
        holdout = sorted(random.Random(20261206).sample(sorted(set(remaining) - smoke), k))
        pool = []
        for i in holdout:
            req = requests[i]
            ident = f"{cat}_{i}"
            need(req["id"] == ident and len(req["question"]) == 1 and
                 [m["role"] for m in req["question"][0]] == ["user"], "BFCL format")
            if ident in excluded:
                encountered.add(ident)
                continue
            item = dict(category=cat, messages=req["question"][0], functions=req["function"])
            if answers[i] is not None:
                need(answers[i]["id"] == ident, "BFCL answer order")
                item["ground_truth"] = answers[i]["ground_truth"]
            text = item["messages"][0]["content"]
            key = normalized(text)
            if key in seen or not eligible(json.dumps(item, ensure_ascii=False)):
                continue
            seen.add(key)
            for f in item["functions"]:
                f["description"] += spec["python_hint"]
            pool.append((i, item))
        print("bfcl", cat, "eligible", len(pool))
        choose = 48 if cat == "irrelevance" else 24
        selected = rng.sample(pool, choose)
        for i, item in selected:
            results.append(item)
            indices.append([cat, i])
    need(encountered == excluded and len(encountered) == 45, "BFCL name exclusions")
    return results, indices


def materialize(folder, bf_folder):
    spec = json.loads((ROOT / "sources.json").read_bytes())
    objs, indexes = {}, {}
    for task in ("arc", "mmlu", "gsm8k"):
        objs[task], indexes[task] = questions(folder, spec["sources"][task], task)
    objs["bfcl"], indexes["bfcl"] = bfcl(bf_folder, spec["bfcl"])
    _, mocks = runpy.run_path(str(ROOT / "panel.py"))["panel"]()
    objs["mock"] = mocks
    return objs, indexes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquets", type=Path, required=True)
    parser.add_argument("--bfcl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    objects, ids = materialize(a.parquets, a.bfcl)
    payload = encoded(objects)
    digest = sha256(payload).hexdigest()
    selection = {k: {"count": len(v), "source_positions_sha256": sha256(encoded(v)).hexdigest()}
                 for k, v in ids.items()}
    inventory = ROOT / "manifest.json"
    if inventory.exists():
        m = json.loads(inventory.read_bytes())
        need(selection == m["selection"] and m["files"]["questions.json"] == digest, "rebuild drift")
    if a.out.exists():
        need(a.out.read_bytes() == payload, "refusing to overwrite")
    else:
        with a.out.open("xb") as f:
            f.write(payload)
    print("Payload SHA-256", digest)
    print(json.dumps(selection, sort_keys=True))


if __name__ == "__main__":
    main()
