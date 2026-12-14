"""Reconstruct ordered public benchmark inputs from local, revision-pinned test parquets.

This script never downloads data or runs a model. The reader supplies each original
parquet. The output arrays contain reference labels. Send only each prompt to a model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
BENCHES = ("arc", "mmlu", "gsm8k")
LETTERS = "ABCDE"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest():
    return json.loads((HERE / "samples.json").read_text(encoding="utf-8"))


def render(bench, r):
    question = r["question"].strip()
    if bench == "gsm8k":
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        require(re.fullmatch(r"-?\d+(\.\d+)?", gold), "Unexpected numeric answer key")
        return dict(prompt=question + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                    gold=gold)
    if bench == "mmlu":
        choices = list(r["choices"])
        require(len(choices) == 4 and r["answer"] in range(4), "Unexpected MMLU choices")
        gold = LETTERS[r["answer"]]
        question = ("The following is a multiple choice question about "
                    + r["subject"].replace("_", " ") + ".\n\n" + question)
    elif bench == "arc":
        choices = list(r["choices"]["text"])
        labels = list(r["choices"]["label"])
        require(3 <= len(labels) == len(choices) <= 5 and r["answerKey"] in labels,
                "Unexpected ARC choices")
        gold = LETTERS[labels.index(r["answerKey"])]
    else:
        raise ValueError("Unknown benchmark")
    opts = "\n".join(f"{LETTERS[i]}. {value}" for i, value in enumerate(choices))
    allowed = LETTERS[:len(choices)]
    valid = ", ".join(allowed[:-1]) + " or " + allowed[-1]
    prompt = question + "\n\n" + opts + f"\n\nAnswer with only the letter ({valid}) of the correct option."
    return dict(prompt=prompt, gold=gold, n_options=len(choices))


def history(spec):
    """Recover the two earlier exclusion sets from their original sampling seeds."""
    all_indices = set(range(spec["population"]))
    used = set(random.Random(20261204).sample(range(spec["population"]), spec["historical_eval"]))
    smoke = set(random.Random(20261205).sample(sorted(all_indices - used), spec["historical_smoke"]))
    return used | smoke


def normalized(record):
    return " ".join(record["prompt"].casefold().split())


def choose(bench, records, spec):
    prior = history(spec)
    seen = {normalized(records[i]) for i in prior}
    eligible = []
    for i, row in enumerate(records):
        if i in prior:
            continue
        if bench != "arc":
            key = normalized(row)
            if key in seen:
                continue
            seen.add(key)
        eligible.append(i)
    require(len(eligible) == spec["eligible"], "Eligibility count mismatch")
    selected = random.Random(spec["seed"]).sample(eligible, spec["count"])
    require(selected == spec["rows_zero_based"], "Selection changed")
    keys = {normalized(records[i]) for i in selected}
    require(len(keys) == spec["count"] and
            not keys.intersection(normalized(records[i]) for i in prior),
            "Prompt collision with selected or earlier items")
    return [records[i] for i in selected]


def encode(bench, records):
    # Preserve the historical byte encodings, including the trailing newline.
    return (json.dumps(records, ensure_ascii=False, separators=(",", ":"),
                       sort_keys=bench != "arc", allow_nan=False) + "\n").encode("utf-8")


def rebuild(bench, parquet_path):
    """Return a list of dictionaries after verifying the parquet and output digests."""
    require(bench in BENCHES, "Unknown benchmark")
    spec = manifest()["benchmarks"][bench]
    path = Path(parquet_path)
    require(sha(path.read_bytes()) == spec["parquet_sha256"], "Parquet SHA256 mismatch " + bench)
    import pyarrow.parquet as pq
    table = pq.ParquetFile(path).read().to_pylist()
    require(len(table) == spec["population"], "Source length mismatch")
    records = [render(bench, row) for row in table]
    selected = choose(bench, records, spec)
    require(sha(encode(bench, selected)) == spec["fixture_sha256"], "Output SHA256 mismatch " + bench)
    return selected


def main():
    parser = argparse.ArgumentParser(description="Reconstruct verified question samples from local files.")
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Directory containing arc.parquet, mmlu.parquet or gsm8k.parquet")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the ordered JSON arrays")
    parser.add_argument("--bench", nargs="+", choices=BENCHES, default=list(BENCHES))
    args = parser.parse_args()
    require(not args.out.exists(), "Choose a new output directory")
    payload = {}
    for bench in dict.fromkeys(args.bench):
        selected = rebuild(bench, args.source_dir / (bench + ".parquet"))
        payload[bench] = encode(bench, selected)
    args.out.mkdir(parents=True, exist_ok=False)
    for bench, data in payload.items():
        (args.out / (bench + ".json")).write_bytes(data)
        print(bench, len(json.loads(data)), sha(data))


if __name__ == "__main__":
    main()
