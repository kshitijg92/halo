# Can the reader still choose a function?

The first experiment asked for a JSON object in ordinary chat. With thinking off, the base reader supplied 96 correct function calls and r3 supplied 28. The other 68 failed the JSON check. No generated answers were stored. We designed this follow-up knowing the first result. We cannot recover discarded responses. The original scores stand.

On 128 fresh requests, native tool calls with thinking off scored 83 correct for base and 122 for r3. One week-label template contributed 29 of the 39 net gains. A more permissive scoring rule yields 116 and 124. Explicitly requiring a call with the native template gave 127 and 126. Asking for JSON in ordinary text gave 127 and 17. Another 104 r3 replies wrapped the correct call in a code block. The same pattern accounted for all 68 misses on the repeat of the older requests. None earned credit.

## Start with the numbers

From the extracted folder, use Python 3.11 or newer. These three checks use only its standard library. They never contact a service, call a function on the model's behalf or load a model.

~~~sh
python3 -I -B -S tests.py
python3 -I -B -S pair.py --verify summary.json
python3 -I -B -S validate.py
~~~

The [protocol](DESIGN.md) and [pre-run clarification](CLARIFICATION.md) explain the progression. [The recorded counts](summary.json) give one joint table per comparison. The [repeat comparison](retention.json) pairs the previously used 96 requests to the same requests in an independent batch under the earlier normalization. Tests verify the score arithmetic and fixture invariants. The counts themselves are observations, not derivable from the input panel without inference.

### How to read a table

- `off_native → new` is the primary comparison. A native call here means a generated block matching the pinned model template under our own explicit parser. We never sent the response through a production tool server. The user request does not demand a function, and some requests can be answered directly. The target still requires the exact call. This is an important limit on the primary comparison.
- `required` adds a fixed instruction to use exactly one available function. `json` asks for one JSON object in a different ordinary-text prompt. The model sees the same request, function descriptions, order and desired arguments. The presentation, instruction wording and required syntax change. Compare base and r3 within a setting.
- `prior` has the same 96 requests as before. `new` has 128 fresh requests split equally among four functions. `direct` has 32 short echo requests that need no tool. Its native and required prompts are identical, so they are checks of repeatability. Neither setting requires an action on these controls. The operators and templates repeat. There are no 128 independent replications of a new skill.
- `gain` counts only r3 correct and `loss` counts only base correct. `both` and `neither` complete the table. A correct action requires the requested representation, the right choice, both arguments with the declared types, no extra fields and a normal stop. Native calls may have a prose preface, as the template permits. `strict_without_preface` removes that allowance.
- `parsed` for JSON checks the name and arguments object. Native parsing additionally checks declared argument keys and types. On direct replies it only checks for nonempty text. `right_name_parsed` is a name match in a parsed call. `named` and `lexical` are literal mention diagnostics only. Do not compare shape rates across formats as if they measured the same requirement.
- `not_stopped` includes a length cap or another nonstandard finish. `unfinished` also includes unexpected reasoning delimiters when thinking is off. `bad_delimiters` counts violations of the delimiter policy. Full contract failures receive no credit even if removing a fence or finding a JSON object in prose could recover a correct answer. `normalized` separately reproduces the earlier post-processing that strips special tokens on the JSON path. It never substitutes for the primary table.
- Native-mode inputs use the tools mechanism described in the [pinned template](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/chat_template.jinja). Only the generated form is evaluated. None of the catalog entries is connected to a real function. Results do not predict the competition's undisclosed general checks.

## Optional rerun with a GPU

Use one H200 per model or evaluate the two local models in separate processes sequentially. Place a trusted copy of [the base BF16 model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) in BASE_DIR and the corresponding merged r3 snapshot in MERGED_DIR. The historical r3 revision starts `61b2aa14`. Review all code and model sources before loading. The runner uses trusted custom model code. The original jobs used `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Software versions are in the summary. Rerun outputs must be new files.

~~~sh
python3 -I -B run_probe.py --model "${BASE_DIR:?}" --out base.json
python3 -I -B run_probe.py --model "${MERGED_DIR:?}" --out tuned.json
python3 -I -B pair.py --base base.json --r3 tuned.json --out rerun.json
python3 -I -B pair.py --verify rerun.json
~~~

The runner retains counts and ordered correctness bits on invented tasks. It does not save generated text. This download includes only aggregate results. The pairing script checked the two input digests before recording a single shared digest for each setting. Without the two separate reports, a reader can verify count relationships but cannot reconstruct historical item pairings independently.

The r3 Hub revision was `61b2aa14bce9b6d1dea0f8b92431d492ad8eb27d`. Record snapshot revisions separately. The runner does not attest model weights. Compare the panel digest and each ordered input fingerprint before interpreting a repetition. A fixed seed cannot guarantee the same results across deployments. The entire follow-up uses one paired model comparison.
