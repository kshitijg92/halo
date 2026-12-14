<!-- Release-specific mirror. Corrected CC BY and CC0 counts come from ATTRIBUTION.jsonl, independent of the pinned row labels. -->
---
license: other
license_name: apache-2.0-and-per-paper-licences
pretty_name: Methods Reader evaluation
language:
- en
tags:
- halo
- white-circle-halo-competition
- biomedical
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: claims.jsonl
---

# Methods-scope eval set

[Submission](https://github.com/kshitijg92/halo/blob/assay-lab-ft-nemotron/competition/SUBMISSION.md) · [Manifest](https://github.com/kshitijg92/halo/blob/assay-lab-ft-nemotron/competition/submission.yaml) · [Evaluation](https://github.com/kshitijg92/halo/blob/assay-lab-ft-nemotron/competition/assay_lab/methods_eval/README_EVAL.md)

Made for the **White Circle Halo Competition** (track `ft-nemotron`).
`build_eval_data.py` filled the numbers in from the data it wrote. We corrected the article licence counts on Dec 10 and updated the credits on Dec 13.

## What it is
{{N_CLAIMS}} published drug-response claims about human cancer cell lines, from {{N_PAPERS}} open-access papers. For each claim, a
model reads the claim and selected passages of the paper (the claim's own sentence or table row, linked legends, and the Methods
paragraphs). It looks for evidence that would exclude the claim under these **reference conditions**.
- the NCI-ALMANAC screener: drug left on the cells 24-96 h (the screen itself uses 48 h);
- a growth or viability readout (the screen uses SRB);
- standard 2D culture;
- the parental (unmodified) cell line;
- the drug given alone, as the free drug;
- a number measured in this paper, not cited.

This is the held-out test set of the Methods-reader entry. **Do not train on it.**

## Files

The Hub preview shows `claims.jsonl` as the test split. The evaluation command reads three files with different schemas. The separate credit file supplies notices for open excerpts.
| File | Rows | Content |
|---|---|---|
| `claims.jsonl` | {{N_CLAIMS}} | `claim_id`, `pmcid`, `doi`, `licence` (the paper's), `matches_reference_conditions` (`"yes"` / `"no"`) |
| `prompts_open.jsonl` | {{N_OPEN}} | claims on the {{N_OPEN_PAPERS}} CC BY / CC0 papers: `messages` (the rendered extract prompt, one user turn), `sha256` (of the canonical JSON of `messages`), `licence`, `generated_with` |
| `nc_claims.jsonl` | {{N_NC}} | claims on the {{N_NC_PAPERS}} papers under non-commercial licences: **no paper text**. `pmcid`, `prompt_sha256`, `xml_sha256`, and a `rebuild` record: unit id, unit kind, the screen's cell-line name and drug NSC, numbers and fixed-schema values, and character offsets for every string taken from the paper |

`claim_id` is an opaque 24-hex identifier. The eval command fetches the {{N_NC_PAPERS}} NC papers' JATS XML from the Europe PMC REST
API at run time. It rebuilds each prompt with the same code that built the test prompts, and uses a claim only if the rebuilt
prompt's sha256 matches `prompt_sha256`. Each complete run covers {{N_CLAIMS}} claims from {{N_PAPERS}} papers, including {{N_OUT}} labelled out of scope. The package supplies {{N_OPEN}} prompts from {{N_OPEN_PAPERS}} open papers. For the other {{N_NC}} prompts, all {{N_NC_PAPERS}} non-commercial papers must be retrieved and all {{N_NC}} prompt hashes must match. Require zero exclusions from reconstruction. A smaller run is diagnostic only.
Use the version with `--require-complete` to stop before generation if any prompt is missing.
Use the same complete claim set for base and r3 with evaluation seeds 1, 2 and 3.

**Canonical JSON** (for every prompt hash):

    json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

## Labels
- `matches_reference_conditions: "yes"` means **no exclusion found**. Missing fields alone never trigger an exclusion.
- `"no"`: at least one condition fails. {{N_OUT}} of {{N_CLAIMS}} claims are `"no"`: {{N_OUT_OPEN}} on open papers, {{N_OUT_NC}} on NC
  papers.
- **Metric.** Score F1 on the `"no"` class. Unreadable replies after one retry count as errors.
  Compute each seed's F1 from counts before averaging the three unrounded rates.
- **Label review.** An AI audit screened all {{N_CLAIMS}} claims. A human reviewed only the 43 flagged claims, with AI second opinions available. For 40 of those 43, the decision was saved after the second opinions were shown. The remaining 120 kept their first-pass labels without human review. A reader that catches a missed exclusion can be penalized.

## Sources and licences
- **Paper text** comes from the Europe PMC open-access full-text XML (REST API `fullTextXML`).
  - Claims come from {{N_PAPERS}} papers: 76 CC BY, 1 CC0, and NC ({{LIC_NC}}).
  - **Correction (Dec 10).** This card first said 71 CC BY and 6 CC0. Five CC BY articles add a CC0 waiver for their data
    (PMC4094550, PMC4249738, PMC4504084, PMC5324334, PMC5667477), and the pipeline labelled their 7 rows `cc0`. The articles
    are CC BY. The data files are pinned by the eval and keep the old labels; `ATTRIBUTION.jsonl` gives each open paper's
    licence as its article states it.
  - Each claim row gives its paper's PMCID, DOI and licence. `ATTRIBUTION.jsonl` has one line for each of the {{N_OPEN_PAPERS}} open papers:
    authors, title, year, journal, DOI, article licence, available licence links, their sources and an attribution
    line. One NC paper (PMC3558206) has no DOI in its XML; its `doi` is empty and the PMCID identifies it.
  - Use [the open-paper credit file](https://github.com/kshitijg92/halo/blob/assay-lab-ft-nemotron/competition/assay_lab/methods_eval/data/ATTRIBUTION.jsonl) for the full author lists and article licences. The Hub copy has the same content. The file includes original copyright statements where supplied, the text and links of each licence notice, publication links and a description of the changes. It distinguishes editors from authors in the contributor metadata.
  - The credit file now links licences for all {{N_OPEN_PAPERS}} open papers (140 rows). The original XML supplied 71 links, including six in nested elements. For three further papers, the matching Crossref record for the version of record links [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). One additional DOI deposit links the same edition without specifying the publication version. Its notice text identifies CC BY without an edition.
  - The remaining two articles have direct links to [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the permissions fields of the current PubMed Central XML. The notice text matches the archived credits after normalizing whitespace. For the latter article, the Crossref start date predates the launch of 4.0. The credit identifies the current deposit. Historical or site-wide notices may differ.
- **Open papers (CC BY / CC0).** Excerpts are redistributed in `prompts_open.jsonl` under each paper's own licence.
  - **Changes made:** passages were selected and truncated by a fixed rule, reordered under their section headings, and the
    claim's sentence or row was marked with `>>>` / `<<<`.
- **NC papers.** No text is redistributed. They are fetched from Europe PMC by whoever runs the eval.
- **Generated content.** The "Extracted fields" lines inside each prompt's CLAIM block were produced by
  `openai/gpt-oss-120b`, an open-weight Apache-2.0 model run on Nebius, as automatic claim extraction (`generated_with`). The
  prompt tells the reader model those fields may be wrong.
- **Project licence.** The [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) applies to the project's compilation, labels, IDs, claim fields and rebuild records to the extent of the project's rights. See the dataset repository's `LICENSE` for the scope and terms.
  The claim fields were extracted by `openai/gpt-oss-120b` (Apache-2.0). Only the 43 flagged claims received AI-assisted human review. The paper excerpts stay
  under their original licences.

## Pipeline
- **Claim units.** Sentences and table rows naming a cell line, an ALMANAC drug and a response cue (`casestudy/code/units.py`).
- **Claim fields.** gpt-oss-120b extraction.
- **Prompt inputs.** `gateA_methods/build_inputs.py`, a fixed character-capped selection rule.
- **Prompt.** `gateA_methods/build_prompts.py` with `prompt_extract.txt`.
- **Decision.** The model returns seven protocol fields. The fixed rule uses six. Exposure mode alone cannot trigger a flag.

The evaluation package contains the reconstruction and scoring code. The broader data pipeline
is documented separately in `competition/assay_lab/pipeline/`.
