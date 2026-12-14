# Methods Reader · training selection and the earlier comparison

The three groups in [facts.json](facts.json) describe the publication identifiers, the training filters and a historical offline experiment on the same 163 claims. Readers can verify their arithmetic without a model. Python 3.11 or later, standard library only.

~~~sh
python3 -I -B -S verify.py
~~~

To recompute the overlap with the two original release files, run the following command from this download. Set both variables to local file paths. Only the PMCID and DOI fields participate. No identifier is printed or stored.

~~~sh
python3 -I -B -S verify.py --training "${TRAIN_JSONL:?}" --claims "${CLAIMS_JSONL:?}"
~~~

All 430 training papers and 95 evaluation papers had PubMed Central identifiers. No identifier occurred in both sets. We also checked the 427 versus 94 distinct nonempty DOIs. Three training rows and one evaluation row had no DOI. We normalized case, removed DOI resolver prefixes and trimmed trailing punctuation. A DOI check offers corroboration. It cannot identify every preprint, duplicate report or mention of a shared measurement. We did not compare protected evaluation text with training text.

## Selection

The teacher panel started with 2,550 candidates. The initial split reserved 303 for validation, using whole papers. Selection used both the teacher’s direct decision and the decision from its seven fields under a fixed rule. The two answers disagreed on 125 of the remaining 2,247 candidates. The quote filter rejected another 1,138, leaving 984. This check included quotations in both teacher replies. A passed check can still mean a quotation matched a prefilled extraction. See the training audit for the separate search in supplied paper passages.

The training builder placed 47 of the 984 in another validation set, leaving 937. It removed 64 training replies with more than 4,096 reasoning tokens. The resulting 873 already excluded difficult examples where the teacher disagreed with itself, could not meet the citation rule or wrote too much. Limiting the sources to CC BY and CC0 papers removed another 169. The 704 remaining examples include 277 teacher flags. There were no duplicates added for class balance.

For procedural details see the article’s links to the pipeline. Relevant files under `competition/assay_lab/pipeline/` are `corpus2_pool/select_teacher.py`, `methods_train/make_sft.py` and `methods_train/run3/filter_open.py`. This archive checks historical counts. It cannot regenerate the original teacher responses.

## Reading the offline results

The `P` key uses the 28 exclusions after review and `L1` uses the 43 preliminary exclusions. A positive is an exclusion. Each record lists true positives, false positives, false negatives, unreadable answers already counted as errors and the unrounded F1. The keyed scores reuse the same outputs. Switching keys changes how the answers are judged.

The token count is the recorded `new_tokens` field, averaged across the 163 scored replies in each model arm. This includes generated reasoning. The keyword rule has no generation. We did not use these means to calculate billing, speed or the total including abandoned attempts. See `methods_train/test/score_test.py` in the pipeline for the original calculation. The larger teacher-selected study reports tokens per claim across attempts. The repeated server evaluation is separate from both.

The audit checks arithmetic. Historical case matching, source text, predictions and resampling records are outside this download. A paired confidence interval cannot be recovered from the marginals alone.

## A possible review policy

Suppose a curator opens every record flagged for exclusion and every record for which the system returns no readable decision after retries. This retrospective calculation estimates the size of the resulting queue, assuming every record is counted once per run. It says nothing about how fast the review is, whether the curator corrects a label, or what happens in a new database.

Run `python3 -I -B -S queue_bounds.py`. [The counts](queue.json) project the six complete original results from the Methods checks and the six repeat results from the separate repetition download. The earlier direct comparison uses [the offline aggregates](facts.json). The verifier checks every feasible margin for up to five records by exhaustive enumeration, plus the seven reported comparisons.

Call the number of unreadable replies U. The scorer makes each one a mistake against the label. An unreadable reply on an eligible claim is already in the false positives. Let X be the unreadable replies on claims that merit exclusion. Those count among the false negatives. From the totals we know

```text
max(0, U − FP) ≤ X ≤ min(U, FN)
reviews = TP + FP + X
exclusions outside the queue = FN − X
```

The minimum queue pairs with the largest number outside it. Subtract the largest tuned queue from the smallest base queue for the most conservative reduction. These are ranges compatible with the stated counts. Further information about which answers failed can tighten them. They are not confidence intervals. The three same-form runs each have a strictly smaller r3 queue even at the conservative end. Against directly asking the base model in the earlier offline test, a tie is possible.
