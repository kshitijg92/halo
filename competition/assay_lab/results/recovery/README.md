# Methods Reader · check the result

**Recompute the scores offline.** [counts.json](counts.json) holds aggregate counts for all nine recorded attempts. [verify_counts.py](verify_counts.py) uses only Python's standard library.

```bash
python3 -I -B -S verify_counts.py
```

Six complete runs on the same 163 claims give mean exclusion F1 of **0.7206 for base and 0.8148 for r3**. The formula is `2 TP / (2 TP + FP + FN)`. Each seed has equal weight. The three incomplete attempts remain visible. A final invalid response already counts as a false positive or false negative.

The script also asks how much those mistakes could explain. Give the base reader credit for every invalid reply and the gain still averages about **4.95 F1 points**. A separate check keeps the first attempts, favors the base on every missing prompt, and also credits every final invalid base reply as a true positive. Even allowing more true positives than the dataset contains, the mean gain stays above **1.47 points**. These are post hoc scoring tests. They hold readable answers fixed and give no estimate of sampling uncertainty.

## Verify the prompts before starting inference

Two CPU checks matched **18 of 18 XML files and 23 of 23 rebuilt prompts**. The Hugging Face run took 986.68 seconds. The local run took 1,052.30 seconds and needed eight retries after HTTP 500 errors. Two earlier local runs hit a 535-second limit before all papers arrived. [Recovery counts](recovery_counts.json) distinguish those attempts. Allow time for the public service before reserving a GPU.

[check_methods.py](check_methods.py) needs Python 3.11+, the trusted `ft-nemotron` release tree and its three evaluation data files. Run from this folder. Point `ROOT` at the checkout and `DATA` at the folder containing `claims.jsonl`, `prompts_open.jsonl` and `nc_claims.jsonl`. Use a private cache outside the checkout.

```bash
ROOT=/path/to/ft-nemotron
DATA=/path/to/methods-evaluation-data
EVALUATOR="$ROOT/competition/assay_lab/methods_eval"
umask 077
CACHE="$(mktemp -d)"

python3 -I -B -S check_methods.py --evaluator "$EVALUATOR" \
  --data "$DATA" --xml-dir "$CACHE" --fetch
python3 -I -B -S check_methods.py --evaluator "$EVALUATOR" \
  --data "$DATA" --xml-dir "$CACHE"
```

The first command retrieves missing XML from Europe PMC anonymously. It needs no GPU or model service. The second verifies the cache offline. Success requires **140 supplied plus 23 reconstructed prompt hashes** from the release and **18 XML files**. Exit code 6 means the check failed. Repeat the fetch command to resume a partial download. Use a fresh cache if existing files fail validation.

Pass `--data "$DATA" --nc-xml-dir "$CACHE"` to the evaluator for each seed. Check 163 scored claims, 95 papers and 23 successful reconstructions on every run. Keep the XML local. The score check verifies arithmetic and the prompt check verifies inputs. Reproducing model outputs requires the separate inference command in the release.
