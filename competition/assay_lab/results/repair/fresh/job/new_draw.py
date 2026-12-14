"""Regenerate the additional Qwen general panel. The input files are public benchmark parquets.

No model, network, training data, earlier predictions or hidden challenge inputs.
"""
import argparse, hashlib, json, os, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recover as r

def digest(data):
    return hashlib.sha256(data).hexdigest()


def select(root, spec, bench):
    import pyarrow.parquet as pq
    # Replay the existing selection exactly. Also exclude its normalized prompt strings.
    used_rows, recent = r.questions(root,spec,bench)
    source = root / spec["repo"].replace("/", "__") / spec["file"]
    table = pq.read_table(r.checked(source, spec["sha256"]))
    n = table.num_rows
    r.need(n == spec["n"], "wrong source file")
    history = set(random.Random(20261204).sample(range(n), 400))
    history.update(random.Random(20261205).sample(sorted(set(range(n)) - history), spec["smoke"]))
    history.update(spec["previous_96"])
    history.update(recent)
    r.need(len(history) == 592 + spec["smoke"], "historical count")
    all_rows = [r.format_row(bench,x) for x in table.to_pylist()]
    historical_text = {r.normalized(all_rows[i]["prompt"]) for i in history}
    r.need(all(r.normalized(row["prompt"]) in historical_text for row in used_rows),"history mismatch")
    pool = []
    seen = set(historical_text)
    for i, row in enumerate(all_rows):
        p = row["prompt"]
        key = r.normalized(p)
        if i in history or key in seen or not r.eligible(p):
            continue
        if bench == "arc" and not r.PHYSICAL.search(p):
            continue
        seen.add(key)
        pool.append(i)
    count = {"arc":80, "gsm8k":32}[bench]
    seed = {"arc":131220269, "gsm8k":131220270}[bench]
    ids = random.Random(seed).sample(pool,count)
    out = [all_rows[i] for i in ids]
    if bench == "arc":
        # Second analysis only. Keep all 80 questions for the primary decision.
        def grams(text):
            import re
            words = re.findall(r"[a-z0-9]+",text.casefold())
            return {tuple(words[j:j+5]) for j in range(len(words)-4)}
        previous = [grams(all_rows[k]["prompt"]) for k in history]
        for row in out:
            current = grams(row["prompt"])
            row["sensitivity"] = all(len(current & p) < 0.90 * len(current | p) for p in previous)
        r.need(sum(x["sensitivity"] for x in out)==79,"sensitivity")
    r.need(not set(ids).intersection(history) and len(set(ids)) == count,"fresh positions")
    return out, dict(draw=seed, eligible=len(pool), historical_positions=len(history), size=count,
                     recent_positions_sha256=digest(r.encoded(recent)),
                     positions_sha256=digest(r.encoded(ids)), overlap_positions=0,
                     overlap_rendered=sum(r.normalized(m["prompt"]) in historical_text for m in out))


def constrained():
    # Eight independently authored instructions, each with eight instances.
    words = ("apricot bunker comet drift engine fresco guitar horizon ivory jewel kettle lantern measure noodle "
             "opera pixel quiver ribbon sailor tunnel umbrella village window xylophone yellow zephyr").split()
    rng = random.Random(530924)
    rows = []
    def add(kind, text, gold):
        rows.append(dict(group=kind, prompt=text, gold=gold))
    for d in rng.sample(words,8):
        a,b,c,e = rng.sample([word for word in words if word != d],4)
        n,m,k = rng.sample(range(10,96),3)
        label = f"{a[0].upper()}{n}{d[-1].upper()}"
        add("reverse", f"Print these words in reverse order, with one plus sign between words. "
            f"Do not reverse the letters. No spaces or extra text.\n{a} {b} {c} {d}",
            "+".join([d,c,b,a]))
        add("copy", f"Write the exact ticket code {label} twice, once on each of two lines. "
            "Put angle brackets around each copy. Add nothing else.",f"<{label}>\n<{label}>")
        add("replace", f"Return the text below, replacing every '{b}' with '{e}'. Preserve the punctuation "
            f"and all other words. No commentary.\n{c}, {b}! {a} and {b}.",f"{c}, {e}! {a} and {e}.")
        add("delimit", f"Surround only the second word of this line with square brackets. "
            f"Output the full modified line and nothing else.\n{a} {d} {c}",f"{a} [{d}] {c}")
        add("transpose", f"Transpose this two-by-two table. Use a single tab between columns and a newline "
            f"between rows. No header, Markdown or explanation.\n{a} {b}\n{c} {e}",f"{a}\t{c}\n{b}\t{e}")
        add("select", f"Print just the values at positions 2 and 4 in the following list, "
            f"starting at position 1. Put a period between them, with no spaces or final punctuation.\n"
            f"{k}, {b}, {m}, {c}, {n}",b+"."+c)
        add("redact", f"Output the following line as it is, except replace each number by the word "
            f"num. Do not add quotes or commentary.\n{a} {k} {b} {n} {e} {m}",f"{a} num {b} num {e} num")
        add("case", f"Return exactly three space-separated copies of the word {d}. "
            "Capitalize all letters of only the middle copy. Give no other text.",f"{d} {d.upper()} {d}")
    rng.shuffle(rows)
    r.need(len({x["prompt"] for x in rows}) == 64,"unique requests")
    return rows


def create(root):
    source=json.loads((HERE/"sources.json").read_bytes())["sources"]
    data, stats = {}, {}
    for b in ("arc","gsm8k"):
        data[b], stats[b] = select(root,source[b],b)
    data["follow"]=constrained()
    stats["follow"] = dict(templates=8,size=64)
    return data,stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    data,stats=create(args.parquets)
    block=r.encoded(data)
    if (HERE/"manifest.json").is_file():
        manifest=json.loads((HERE/"manifest.json").read_bytes())
        r.need(manifest["selection"] == stats,"selection drift")
        r.need(manifest["files"]["questions.json"]==digest(block),"payload drift")
    with args.out.open("xb") as f:
        f.write(block)
    print(json.dumps(stats,sort_keys=True),digest(block))


if __name__ == "__main__":
    main()
