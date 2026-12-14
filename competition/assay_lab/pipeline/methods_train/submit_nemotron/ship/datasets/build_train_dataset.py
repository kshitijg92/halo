"""Build the HF form of the r3 training file (704 rows, CC BY / CC0) for upload as a private dataset repo.

Input:  methods_train/data_r3/sft_extract_reasoning_open_train.jsonl (+ .meta.jsonl, paired by position, as run3/filter_open.py
        wrote them) and each paper's Europe PMC JATS XML in corpus2/fulltext/xml/ (title, authors, journal, year, licence URL).
Output: datasets/train_hf/train.jsonl   one line per r3 row, same order. Each line is the r3 line with its closing "}" replaced
                                        by flat string fields, so the bytes of `messages` (and everything before it) are
                                        unchanged: new_line.startswith(old_line[:-1]) is asserted for every row.
        datasets/train_hf/README.md     the dataset card draft (YAML front matter pins the one data file to split `train`).
        datasets/BUILD_TRAIN.json       counts, checks and sha256 values (kept outside the staged folder so it is not uploaded).
Added columns: pmcid, doi, licence, licence_url, attribution, episode_id (opaque id, the same as the meta's). None of them is
named like a column Halo renders (tools, text, prompt, conversation, image(s)); Halo's SFT path removes every column after it
tokenizes `messages` (prepare_chat_text_split: remove_columns=all), so they never reach training.
Usage: python3 -I -B build_train_dataset.py [--check]   (--check: rebuild in memory and compare with the staged files)"""
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

R = "/workspace/participant/halo-assay-investigator/assay_lab"
SRC = f"{R}/methods_train/data_r3/sft_extract_reasoning_open_train.jsonl"
SRC_SHA256 = "f1ed3db792342005623e21170189891d6a28b45bbbdf63c6ffdddc45c5925ec3"  # r3's training file (run3/HASHLOG, PLAN.md)
XML_DIR = f"{R}/corpus2/fulltext/xml"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "train_hf")
OPEN = ("cc-by", "cc0")
LICENCE_NAME = {"cc-by": "CC BY", "cc0": "CC0"}


def _tag(el):
    return el.tag.split("}")[-1]


def _text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def paper_attribution(pmcid):
    root = ET.parse(f"{XML_DIR}/{pmcid}.xml").getroot()
    am = next((e for e in root.iter() if _tag(e) == "article-meta"), root)
    title = next((_text(e) for e in am.iter() if _tag(e) == "article-title"), "")
    journal = next((_text(e) for e in root.iter() if _tag(e) == "journal-title"), "")
    authors = []
    for c in am.iter():
        if _tag(c) == "contrib" and c.get("contrib-type") == "author":
            n = next((x for x in c.iter() if _tag(x) == "name"), None)
            if n is not None:
                sur = next((_text(x) for x in n if _tag(x) == "surname"), "")
                giv = next((_text(x) for x in n if _tag(x) == "given-names"), "")
                authors.append(f"{sur} {giv}".strip())
            else:
                col = next((_text(x) for x in c.iter() if _tag(x) == "collab"), "")
                if col:
                    authors.append(col)
    years = sorted({_text(y) for d in am.iter() if _tag(d) == "pub-date" for y in d if _tag(y) == "year" and _text(y).isdigit()})
    lic = [e for e in root.iter() if _tag(e) in ("license", "license_ref")]
    perm_text = " ".join(_text(e) for e in root.iter() if _tag(e) in ("license", "permissions"))
    primary = [v for e in lic for k, v in e.attrib.items() if k.endswith("href")] + [_text(e) for e in lic if _tag(e) == "license_ref"]
    primary = [h for h in primary if "creativecommons.org" in h]
    in_text = re.findall(r"https?://(?:www\.)?creativecommons\.org/(?:licenses|publicdomain)/[a-z/-]+[0-9.]*/?", perm_text)
    urls = primary or in_text
    # The article's licence. The pipeline's textutil.classify_licence tests "cc0"/"public domain" first, so a CC BY article whose
    # permissions add a CC0 waiver for its *data* is classed cc0; here the licence URL (then the wording) decides.
    if urls and "/licenses/by/" in urls[0]:
        article = "cc-by"
    elif urls and "/publicdomain/zero/" in urls[0]:
        article = "cc0"
    elif re.search(r"creative commons attribution", perm_text, re.I) and not re.search(r"non-?commercial|no-?deriv", perm_text, re.I):
        article = "cc-by"
    else:
        article = None
    return {"title": title, "journal": journal, "authors": authors, "year": years[0] if years else "",
            "licence_url": urls[0] if urls else "", "article_licence": article}


def attribution_line(a, pmcid, doi, licence):
    who = ", ".join(a["authors"][:3]) + (" et al." if len(a["authors"]) > 3 else "") if a["authors"] else "Authors as listed in the article"
    parts = [f"{who} ({a['year']})." if a["year"] else f"{who}.", f"{a['title']}." if a["title"] else "",
             f"{a['journal']}." if a["journal"] else "", f"doi:{doi}." if doi else "", f"{pmcid} (Europe PMC open-access full text).",
             f"Licence: {LICENCE_NAME[licence]}" + (f" ({a['licence_url']})." if a["licence_url"] else " (as stated in the article)."),
             "Excerpts selected, truncated and marked; see the dataset card."]
    return " ".join(p for p in parts if p)


def build():
    raw = open(SRC, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SRC_SHA256, "r3 training file changed"
    lines = raw.decode("utf-8").split("\n")
    assert lines[-1] == "", "expected a trailing newline"
    lines = lines[:-1]
    meta = [json.loads(x) for x in open(SRC + ".meta.jsonl", encoding="utf-8").read().splitlines()]
    assert len(lines) == len(meta) == 704, (len(lines), len(meta))
    cache, out, checks, reclass = {}, [], Counter(), {}
    for i, (line, m) in enumerate(zip(lines, meta)):
        assert line.startswith('{"messages": ') and line.endswith("}"), f"row {i}: unexpected line shape"
        row = json.loads(line)
        assert list(row) == ["messages"], f"row {i}: keys {list(row)}"
        assert m["licence"] in OPEN, f"row {i}: licence {m['licence']}"
        user = row["messages"][0]["content"]
        # The meta is paired by position only (filter_open.py): check the row names the meta's line and drug.
        assert m["line_as_written"] in user and m["drug_as_written"] in user, f"row {i}: meta pairing check failed"
        checks["pairing_ok"] += 1
        pmcid = m["paper"]
        assert re.fullmatch(r"PMC\d+", pmcid), pmcid
        if pmcid not in cache:
            cache[pmcid] = paper_attribution(pmcid)
        a = cache[pmcid]
        licence = a["article_licence"] or m["licence"]
        assert licence in OPEN, (pmcid, licence)
        if licence != m["licence"]:
            reclass[pmcid] = f"{m['licence']} -> {licence}"
        extra = {"pmcid": pmcid, "doi": m["doi"] or "", "licence": licence, "licence_url": a["licence_url"],
                 "attribution": attribution_line(a, pmcid, m["doi"], licence), "episode_id": m["episode_id"]}
        assert all(isinstance(v, str) for v in extra.values())
        tail = "".join(f", {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in extra.items())
        new = line[:-1] + tail + "}"
        # byte identity of everything up to and including the messages value
        assert new.startswith(line[:-1]) and json.loads(new)["messages"] == row["messages"]
        assert list(json.loads(new)) == ["messages", *extra]
        out.append(new)
        checks["no_licence_url_in_xml"] += not a["licence_url"]
        checks["licence_from_wording_or_pipeline"] += not a["licence_url"]
        checks["no_authors_in_xml"] += not a["authors"]
        checks["no_doi"] += not m["doi"]
    data = ("\n".join(out) + "\n").encode("utf-8")
    final = [json.loads(x) for x in out]
    lic_rows = Counter(r["licence"] for r in final)
    lic_papers = Counter({r["pmcid"]: r["licence"] for r in final}.values())
    pipeline_rows = Counter(m["licence"] for m in meta)
    url_kinds = Counter(re.sub(r"https?://(www\.)?", "", a["licence_url"]).rstrip("/") or "(none)" for a in cache.values())
    report = {"source": os.path.relpath(SRC, R), "source_sha256": SRC_SHA256, "rows": len(out), "papers": len(cache),
              "licence_rows": dict(lic_rows), "licence_papers": dict(lic_papers),
              "pipeline_licence_rows": dict(pipeline_rows), "licence_reclassified_papers": reclass, "licence_url_kinds": dict(url_kinds),
              "checks": dict(checks), "added_columns": ["pmcid", "doi", "licence", "licence_url", "attribution", "episode_id"],
              "train_jsonl_sha256": hashlib.sha256(data).hexdigest(), "train_jsonl_bytes": len(data),
              "messages_canonical_sha256": hashlib.sha256("\n".join(
                  json.dumps(json.loads(x)["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")) for x in lines
              ).encode()).hexdigest()}
    return data, report


CARD = """---
license: other
license_name: per-row-cc-by-or-cc0-see-card
pretty_name: Methods-reader SFT rows (CC BY / CC0 papers), r3
language:
- en
tags:
- halo
- white-circle-halo-competition
- biomedical
- sft
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---

# Methods-reader SFT rows, run r3 (DRAFT dataset card)

**Status: draft for owner review. Private until the final submission.** Made for the **White Circle Halo Competition**
(track `ft-nemotron`). This is the full training set of the r3 LoRA on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## What it is
{rows} chat rows for supervised fine-tuning with Halo (`conversation_field: messages`). Each row is one published
drug-response claim about a human cancer cell line plus selected passages of the paper's Methods (user turn), and a teacher
model's answer (assistant turn): seven protocol fields that a fixed rule turns into "does the experiment match the reference
conditions". The assistant turn also carries the teacher's reasoning in `reasoning_content`.

## Columns
| Column | Content |
|---|---|
| `messages` | `[user, assistant]`; the assistant message has `content` and `reasoning_content`. Byte-identical to the r3 training file (sha256 `{src_sha_short}…`) |
| `pmcid` | the source paper's PubMed Central id |
| `doi` | the paper's DOI (empty for {no_doi} rows whose XML has none) |
| `licence` | the article's licence, `cc-by` or `cc0`, from its JATS `<license>` element (URL first, then wording) |
| `licence_url` | the Creative Commons URL in the paper's JATS `<license>` element (empty where the XML gives none) |
| `attribution` | authors, year, title, journal, DOI, PMCID and licence, built from the paper's XML |
| `episode_id` | opaque row id used by the pipeline |

Halo's SFT path tokenizes only `messages`; it drops every other column after tokenizing, so the extra columns do not change
the training input (checked token for token, see the submission's ship notes).

## Sources and licences
- **Paper text:** Europe PMC open-access full-text XML. {papers} papers: {papers_ccby} CC BY and {papers_cc0} CC0
  ({rows_ccby} and {rows_cc0} rows). Only rows on CC BY / CC0 papers are included; every `<license>` element of the {papers}
  papers was re-read and none carries non-commercial or no-derivatives wording.
- **Licence column vs the pipeline's class:** the pipeline classed {reclass_n} of these papers `cc0` because their permissions
  add a CC0 waiver for the article's *data*; their article licence is CC BY, and they are listed as `cc-by` here. The r3
  selection (CC BY or CC0) is unchanged by this.
- **Changes made to the paper text:** passages were selected and truncated by a fixed rule, reordered under their section
  headings, and the claim's sentence or table row was marked with `>>>` / `<<<`. Each row's `attribution` names its source.
- **Generated content (`generated_with`):**
  - the assistant turns (answer and `reasoning_content`): `baseten: nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` (teacher);
  - the "Extracted fields" lines inside each user turn's CLAIM block: `openai/gpt-oss-120b` (automatic claim extraction).
    **TODO (owner): confirm the service** (the eval set's card names Nebius; the pipeline meta for these rows does not).
- **Licence of the generated parts and of this compilation:** TODO (owner decision; check the teacher model's licence terms for
  redistributing its outputs). The paper excerpts stay under each paper's own licence (CC BY or CC0, per row).

## How it was made
- Pipeline code: TODO (owner: path in the public fork). The rows are run 2b's training rows filtered to CC BY / CC0 papers
  (`run3/filter_open.py`), nothing else changed; the licence class comes from each paper's JATS `<license>` element.
- No row comes from the held-out eval papers' claims (the eval set is a separate dataset).

## Intended use and limitations
- Intended use: reproducing the r3 SFT run of the White Circle Halo Competition entry. Not a benchmark.
- The teacher's answers are model output, not expert annotation; some are wrong.
"""


def card(rep):
    return (CARD.replace("{rows}", str(rep["rows"])).replace("{src_sha_short}", rep["source_sha256"][:16])
            .replace("{no_doi}", str(rep["checks"].get("no_doi", 0))).replace("{papers}", str(rep["papers"]))
            .replace("{papers_ccby}", str(rep["licence_papers"].get("cc-by", 0)))
            .replace("{papers_cc0}", str(rep["licence_papers"].get("cc0", 0)))
            .replace("{rows_ccby}", str(rep["licence_rows"].get("cc-by", 0)))
            .replace("{rows_cc0}", str(rep["licence_rows"].get("cc0", 0)))
            .replace("{reclass_n}", str(len(rep["licence_reclassified_papers"]))))


def main():
    data, rep = build()
    md = card(rep).encode("utf-8")
    rep["readme_sha256"] = hashlib.sha256(md).hexdigest()
    if "--check" in sys.argv:
        ok = (open(os.path.join(OUT_DIR, "train.jsonl"), "rb").read() == data
              and open(os.path.join(OUT_DIR, "README.md"), "rb").read() == md)
        print(json.dumps({"staged_equals_rebuild": ok, "train_jsonl_sha256": rep["train_jsonl_sha256"]}))
        sys.exit(0 if ok else 1)
    os.makedirs(OUT_DIR, exist_ok=True)
    assert sorted(os.listdir(OUT_DIR)) in ([], ["README.md", "train.jsonl"]), os.listdir(OUT_DIR)
    with open(os.path.join(OUT_DIR, "train.jsonl"), "wb") as f:
        f.write(data)
    with open(os.path.join(OUT_DIR, "README.md"), "wb") as f:
        f.write(md)
    with open(os.path.join(HERE, "BUILD_TRAIN.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
