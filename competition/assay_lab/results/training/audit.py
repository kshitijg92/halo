"""Offline aggregate audit for the released Methods Reader r3 train.jsonl. Python 3.10+, standard library only."""
import collections
import hashlib
import json
import math
import pathlib
import re
import sys
import unicodedata

EXPECTED = "48f7dd6f172e77a6f6fe48c7e6accf1d4f137bd9bdd3c2a2262e03acd1971245"
SCHEMA = "5d8bbcc47ad2804ba4b3a12067d1626f04251768a6032bf86560346c8ee0e581"
# Digests of fixed prompt-template regions surrounding the claim and rendered publication context.
PREFIX = "fc88144d76703e6627c651192ae1b114409c9c54dc8a097eba99608fdbd1db8e"
MIDDLE = "1bd3976e1538786dfbd770476f83129645988e2310c4043a89d836a88083d9b9"
SUFFIX = "636544b3df9970e5f05763fe5d3dcb1665b086b6412f96f2de5928821ad0dd4d"
SEED = "Assay Investigator r3 training audit v1:"
HYPHEN = dict.fromkeys([8208, 8209, 8210, 8211, 8212, 8722, 8259, 65123, 65293], "-")
SPACE = dict.fromkeys([160, 8194, 8195, 8201, 8202, 8239, 8199], " ")
Counter = collections.Counter


def digest(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("unexpected format")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items))
    return obj


def invalid(_):
    raise ValueError("invalid constant")


def decode(s):
    return json.loads(s, object_pairs_hook=unique, parse_constant=invalid)


def load(path):
    p = pathlib.Path(path)
    require(p.is_file() and p.stat().st_size == 15095778)
    data = p.read_bytes()
    require(hashlib.sha256(data).hexdigest() == EXPECTED)
    rows = [decode(s.decode("utf-8")) for s in data.splitlines()]
    require(len(rows) == 704)
    return rows


def sample(n):
    return set(sorted(range(n), key=lambda i: (digest(SEED + str(i)), i))[:100])


def valid_target(answer):
    if not isinstance(answer, dict) or digest(json.dumps(sorted(answer), separators=(",", ":"))) != SCHEMA:
        return False
    for pair in answer.values():
        if not isinstance(pair, dict) or set(pair) != {"quote", "value"} or type(pair["quote"]) is not str:
            return False
        x = pair["value"]
        if type(x) is str and x.strip():
            continue
        xs = x if isinstance(x, list) else [x]
        if not xs or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in xs):
            return False
    return True


def delimiter(prompt):
    # Recover only the static separator from a pinned record. Do not output any prompt text.
    for i in range(118, len(prompt) - 3467):
        if digest(prompt[i:i + 116]) == MIDDLE:
            return prompt[i:i + 116]
    raise ValueError("unknown separator")


def source_span(prompt, middle):
    require(digest(prompt[:118]) == PREFIX and digest(prompt[-3467:]) == SUFFIX and prompt.count(middle) == 1)
    text = prompt.split(middle, 1)[1][:-3467]
    require(bool(text))
    return text


def normalize(s):
    s = s.translate(HYPHEN).translate(SPACE).replace(chr(956), chr(181))
    return re.sub(r"\s+", " ", s).strip()


def quote_category(q, source, normal_source, normal_prompt):
    if not q.strip():
        return "blank"
    needle = normalize(q).strip(' ."\'')
    if not needle:
        return "no_searchable_text"
    if q in source:
        return "literal_source"
    if needle in normal_source:
        return "normalized_source"
    if needle in normal_prompt:
        return "elsewhere_in_prompt"
    return "no_match_in_prompt"


def record(row, middle):
    m = row["messages"]
    require(len(m) == 2 and [v["role"] for v in m] == ["user", "assistant"])
    prompt, target, reasoning = m[0]["content"], m[1]["content"], m[1]["reasoning_content"]
    require(all(type(x) is str and x.strip() for x in (prompt, target, reasoning)))
    source = source_span(prompt, middle)
    norm_source, norm_prompt = normalize(source), normalize(prompt)
    counts = Counter()
    try:
        answer = decode(target)
        require(valid_target(answer))
    except (TypeError, ValueError):
        return Counter({"structural_failure": 1})
    counts["strict_structure"] = 1
    for item in answer.values():
        q, value = item["quote"], item["value"]
        status = quote_category(q, source, norm_source, norm_prompt)
        kind = "unstated" if re.sub(r"[\s\-]+", "_", str(value).strip().lower()).strip("_") == "not_stated" else "reported"
        counts[kind + "_" + status] += 1
        if status in ("literal_source", "normalized_source"):
            if len(re.findall(r"\w+", q)) <= 2:
                counts["short_matching_span"] += 1
        elif kind == "reported":
            counts["reported_without_source_match"] += 1
        if status in ("no_match_in_prompt", "elsewhere_in_prompt"):
            chunks = [x.strip() for x in re.split(r"\.{3,}|…", normalize(q)) if x.strip()]
            if len(chunks) >= 2 and all(x in norm_source for x in chunks):
                counts["unmatched_containing_separate_matching_pieces"] += 1
    return counts


# These names are aggregate categories. The release-mode parser uses no case-specific mappings.
FIELD = dict(zip(("582ec46cd705","1808bf58de68","9a46d3ff3e39","2ec40acc737a","a1419ba5bf68","703e3935e411","60c411b2baec"),
                 ("duration","exposure_mode","readout","format","cell_status","provenance","treatment")))
EXTRACTION = "3cd02a6e5adc8db729321c9bb9c905ddda7e2e252bd5271a8110a13dda1a7321"
HEADINGS = [(19, "61602b1447fc09d6537c0729cb8bae8665b46181a68809008a4396df8cfa2df7", "adjacent"),
            (15, "6e2f109e6d08b8f911a703ffaaca539b68de2fd0ea0abb92590c71e96c7f3812", "adjacent"),
            (86, "482a5d82233ca48d2acf0012ed78810d0d2538ec4cc4a16cec3de300b91b7ff7", "extra_methods")]


def regions(prompt, middle):
    # A separate input component contains publication excerpts followed by automatically prefilled fields.
    lines = prompt[118:].split(middle, 1)[0].splitlines()
    sep, = (j for j, l in enumerate(lines) if digest(l) == EXTRACTION)
    require(len(lines) == sep + 10 and digest(lines[1]) == "84e0243d943a9db347a6af75c7e9d83519c1d13c2db93ec1a0bf1810812a47cc")
    kind = "table" if "table" in lines[0].lower() else "sentence"
    require(kind == "table" or "sentence" in lines[0].lower())
    pieces = []
    for text in lines[2:sep]:
        for width, signature, role in HEADINGS:
            if digest(text[:width]) == signature:
                pieces.append((role, text[width:]))
                break
        else:
            pieces.append(("claim_unit", text))
    require(len(pieces) == sep-2)
    return kind, pieces, "\n".join(lines[sep+1:])


def locations(row, middle):
    prompt = row["messages"][0]["content"]
    source = source_span(prompt, middle)
    norm_source = normalize(source)
    kind, pieces, extract = regions(prompt, middle)
    layers = Counter()
    try:
        answer = decode(row["messages"][1]["content"])
        require(valid_target(answer))
    except (TypeError, ValueError):
        return kind, layers
    for field, val in answer.items():
        span = val["quote"]
        if not span.strip():
            continue
        field_type = FIELD[digest(field)[:12]]
        layers["nonblank"] += 1
        if span in source:
            continue
        layers["context_literal"] += 1
        literal_elsewhere = {k for k, v in pieces if span in v}
        if not literal_elsewhere:
            layers["all_excerpts_literal"] += 1
        if quote_category(span, source, norm_source, "") == "normalized_source":
            continue
        layers["context_normalized"] += 1
        layers["field_" + field_type] += 1
        if field_type != "exposure_mode":
            layers["context_six_deciding_fields"] += 1
        recovered = {k for k,v in pieces if quote_category(span, v, normalize(v), "") in ("normalized_source","literal_source")}
        if not recovered.intersection({"claim_unit","adjacent"}):
            layers["context_and_local_excerpt"] += 1
        if not recovered:
            layers["all_excerpts_normalized"] += 1
            layers["unresolved_" + field_type] += 1
            if span in extract:
                layers["prefill_only"] += 1
            elif quote_category(span, extract, normalize(extract), "") != "normalized_source":
                layers["without_prefill_match"] += 1
        else:
            require(len(recovered) == 1)
            layers["rescued_" + next(iter(recovered))] += 1
            if literal_elsewhere:
                layers["rescued_literal"] += 1
            if span in extract:
                layers["also_in_prefill"] += 1
        if quote_category(span, prompt, normalize(prompt), "") not in ("normalized_source", "literal_source"):
            layers["whole_prompt"] += 1
    return kind, layers


def localization(stats, subset):
    kinds = {kind for kind, _ in stats}
    counts = [stat for i, (_, stat) in enumerate(stats) if i in subset]
    tests = ("context_literal","context_normalized","context_six_deciding_fields","context_and_local_excerpt",
             "all_excerpts_literal","all_excerpts_normalized","whole_prompt")
    keys = ["rescued_claim_unit","rescued_adjacent","rescued_extra_methods","rescued_literal",
            "prefill_only","also_in_prefill","without_prefill_match","nonblank"]
    kept = [s for s in counts if not s["all_excerpts_normalized"]]
    return dict(
        no_match={k: {"spans":sum(s[k] for s in counts),"rows":sum(s[k]>0 for s in counts)} for k in tests},
        source_kind={k: {"rows":sum(i in subset and kind==k for i,(kind,_) in enumerate(stats)),
            "rows_missing_context":sum(i in subset and kind==k and s["context_normalized"]>0 for i,(kind,s) in enumerate(stats)),
            "rows_missing_all_excerpts":sum(i in subset and kind==k and s["all_excerpts_normalized"]>0 for i,(kind,s) in enumerate(stats))} for k in kinds},
        field_breakdown={k: {"missing_context":sum(s["field_"+k] for s in counts),
            "missing_all_excerpts":sum(s["unresolved_"+k] for s in counts)} for k in FIELD.values()},
        regions={k: sum(s[k] for s in counts) for k in keys},
        excluding_unresolved_rows={"rows":len(kept),"remaining_rows_missing_context":sum(s["context_normalized"]>0 for s in kept)},
        context_misses_per_row=dict(Counter(s["context_normalized"] for s in counts)))

def fold(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def duplicate_groups(keys, subset):
    groups = collections.defaultdict(list)
    for i, value in enumerate(keys):
        groups[value].append(i)
    counts = [sum(i in subset for i in ids) for ids in groups.values() if len(ids) > 1]
    return {"groups_touching_subset": sum(x > 0 for x in counts), "subset_rows_with_copy": sum(counts)}


def similarity(rows, selections):
    # Exact posting-list intersections. Grouping postings that are identical avoids repeated additions.
    inverted = collections.defaultdict(list)
    for i, r in enumerate(rows):
        tokens = re.findall(r"\w+", fold(r["messages"][0]["content"]))
        for term in set(zip(*(tokens[j:] for j in range(5)))):
            inverted[term].append(i)
    groups = Counter(tuple(ids) for ids in inverted.values())
    del inverted
    ordered = sorted(groups, key=len)
    pos, n = 0, len(rows)
    intersections = [[0] * i for i in range(n)]
    sizes = [0] * n
    result = {name: {} for name in selections}
    for cutoff in (1, 5, 10, None):
        # Strip features with document frequency >= the chosen percentage.
        while pos < len(ordered) and (cutoff is None or 100 * len(ordered[pos]) < n * cutoff):
            ids = ordered[pos]
            weight = groups[ids]
            for k, i in enumerate(ids):
                sizes[i] += weight
                for j in ids[:k]:
                    intersections[i][j] += weight
            pos += 1
        for threshold in ((90, 80) if cutoff == 5 else (90,)):
            key = ("raw" if cutoff is None else "drop_df_ge_" + str(cutoff) + "pct") + "_j" + str(threshold)
            pairs = []
            for i, overlaps in enumerate(intersections):
                for j, count in enumerate(overlaps):
                    if count and 100 * count >= threshold * (sizes[i] + sizes[j] - count):
                        pairs.append((i, j, rows[i]["pmcid"] == rows[j]["pmcid"]))
            for label, subset in selections.items():
                touched = [(i, j, same) for i, j, same in pairs if i in subset or j in subset]
                related = {k for i, j, _ in touched for k in (i, j)}
                cross = {k for i, j, same in touched if not same for k in (i, j)}
                result[label][key] = dict(pairs_touching_subset=len(touched),
                    same_paper=sum(s for _, _, s in touched), different_papers=sum(not s for _, _, s in touched),
                    subset_rows_with_neighbor=len(related & subset), subset_rows_with_cross_paper_neighbor=len(cross & subset),
                    empty_feature_rows=sum(not sizes[i] for i in subset))
    return result


def audit(rows):
    n = len(rows)
    selections = {"full": set(range(n)), "sample_100": sample(n)}
    middle = delimiter(rows[0]["messages"][0]["content"])
    outcomes = [record(r, middle) for r in rows]
    neighbors = similarity(rows, selections)
    coverage = [locations(r, middle) for r in rows]
    by_paper = Counter(r["pmcid"] for r in rows)
    projections = {
        "conversation": [json.dumps(r["messages"], sort_keys=True, ensure_ascii=False) for r in rows],
        "user": [r["messages"][0]["content"] for r in rows],
        "normalized_user": [fold(r["messages"][0]["content"]) for r in rows],
        "target_without_reasoning": [r["messages"][1]["content"] for r in rows],
        "episode_id": [r["episode_id"] for r in rows],
    }
    result = {"file_sha256": EXPECTED, "sample_selection": SEED, "possible_unordered_pairs": n * (n-1) // 2}
    for name, subset in selections.items():
        chosen = [rows[i] for i in sorted(subset)]
        papers = {r["pmcid"] for r in chosen}
        labels = sorted({key for stat in outcomes for key in stat})
        strata = Counter("one" if by_paper[r["pmcid"]] == 1 else "two_to_three" if by_paper[r["pmcid"]] < 4 else "four_or_more" for r in chosen)
        counts = {key: sum(outcomes[i][key] for i in subset) for key in labels}
        affected = {key: sum(outcomes[i][key] > 0 for i in subset) for key in labels}
        result[name] = dict(rows=len(subset), papers=len(papers), paper_multiplicity_by_row=dict(strata),
            max_rows_per_paper_in_subset=max(Counter(r["pmcid"] for r in chosen).values()),
            missing_doi=sum(not r["doi"] for r in chosen), missing_license_url=sum(not r["licence_url"] for r in chosen),
            missing_attribution=sum(not r["attribution"].strip() for r in chosen),
            public_domain_rows=sum(r["licence"] == "cc0" for r in chosen),
            open_attribution_rows=sum(r["licence"] == "cc-by" for r in chosen),
            counts=counts, affected_rows=affected, localization=localization(coverage, subset),
            exact={k: duplicate_groups(v, subset) for k,v in projections.items()}, neighbors=neighbors[name])
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -I -B audit.py train.jsonl")
    try:
        answer = audit(load(sys.argv[1]))
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        raise SystemExit("Training file fingerprint or schema mismatch. No records printed.") from None
    print(json.dumps(answer, sort_keys=True, indent=2))
