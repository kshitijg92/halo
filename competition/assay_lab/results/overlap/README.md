# How much was familiar?

**The task and its language are familiar.** These comparisons test a trained procedure on held-out records within familiar environments. They do not estimate how much of any answer came from memory. We compared the actual clean training file with the recorded evaluation and the inputs of auxiliary checks. [Aggregate counts](counts.json). The nearest-neighbor measure is maximum Jaccard similarity of sets of five consecutive words within the same training family.

| Evaluation | Openings | Distinct openings | Exact openings in training | Repeated claims | Highest opening similarity |
|---|---:|---:|---:|---:|---:|
| Growth challenge | 67 | 67 | 0 | 0 | .6242 |
| Regular layout | 67 | 67 | 0 | 67 | .6981 |
| Cell Painting | 384 | 177 | 0 | 0 | .9783 |
| Fictional evidence check | 96 | 48 | 0 | 0 | .6025 |

**Growth.** Both layouts show the same 134 displayed rows. All four regular claim templates occur in training. Across the relevant retained tables, five of six cell lines, two of eleven compounds, three of 34 combinations and three of 110 keys including dose also occur in training. None of the 134 rows match after including the measurement. Keys use archived aliases, uppercase alphanumeric names, table-scale normalization, three significant digits for dose and four for measurement. This check depends on that resolution. The challenge layout enters the primary score.

**Cell Painting.** The shared instructions and other fixed text account for 1,065 words per opening, a median 97.89% of its length. Treating that similarity as evidence of a copied observation would be misleading. The same-family comparison covered 1,200 training items. None of the 41 normalized plates, 68 acquisition source keys or 264 perturbation IDs in the 384 evaluation members recur there. Three acquisition display labels do recur. So do the cell type and 8,388 of 9,850 feature names. One cannot infer independence of the underlying biology from distinct identifiers.

**Tools.** The earlier 125-row disclosure refers to overlap between the final name segment of a training function and the 980 main and held-out BFCL items. Using all 1,240 source items instead, 130 of the 1,993 training rows and 135 declarations have such a match. The 144 scored items have zero. Exclusion by name was deliberate. Eight scored requests match the text of an earlier main or smoke prompt verbatim, nine after normalization, with no identical complete menu. This makes the diagnostic a reused test. See the [general comparison](../general/README.md) for scoring details. The [historical BFCL source](https://github.com/ShishirPatil/gorilla/tree/cd9429ccf3d4d04156affe883c495b3b047e6b64/berkeley-function-call-leaderboard) supplies the function metadata.

**Lineage.** Removing 961 rows from 584 earlier episodes left 13,023 rows in their original order, including the original tool examples. The [rebuild receipt](replay.json) covers both a reconstruction from episode files and one from public inputs. A training prompt match and prior exposure of a diagnostic to the developers are separate questions. These tests cannot address what the base model saw before fine-tuning.

