# The two ways the first design failed

On December 1, before we trained the release adapter, we used OpenRouter to ask a cheaper question. Would our proposed task distinguish a model that could investigate a claim from one that could write and run a program?

In the programming task, Qwen3.5-9B made four attempts per item on 30 development items. Of 120 attempts, 94 programs crashed, 12 replies ended without code, one request failed, and 13 attempts returned a valid answer. Only one got the full set of measurements right. We would have rewarded programming reliability heavily.

A second task offered choices and named the control in the claim. Qwen3.5-9B and gpt-oss-120b each solved both halves of all 32 development pairs on every repeat, four and two repeats respectively. The smaller model had no room to improve on this measure.

These failures motivated a task with a fixed action interface and evidence checked against the observations the model opened. Neither pilot contributes a row or a point to the V3C evaluation. The pilot models were used as references, and the release model is Qwen3-8B.

## What ran through OpenRouter

| Requested model ID | Response records | Input tokens | Output tokens |
|---|---:|---:|---:|
| `qwen/qwen3.5-9b` | 639 | 746,501 | 758,580 |
| `qwen/qwen3-vl-8b-instruct` | 601 | 683,844 | 435,046 |
| `openai/gpt-oss-120b` | 362 | 481,433 | 1,308,038 |
| Total | 1,602 | 1,911,778 | 2,501,664 |

The client recorded $1.12953519624 in response usage, approximately $1.13. There were 3 smoke records, 309 during program generation, 39 during grading and 1,251 during the pair test. One attempt can cause several model calls. Multiple responses can share a request tag. These totals count logged responses including retries, without treating them as unique prompts, successful attempts or an invoice. The model IDs are as requested. We could not verify the hosted weight revisions.

The [client](openrouter_client.py) retains the original request and usage logic, with explicit inputs for credentials and ledger location and shorter error messages. The [grouped ledger](usage.json) contains no prompt or reply text. It identifies the original private ledger by digest. The [offline check](check_pilot.py) validates the arithmetic and category totals from these aggregates. It cannot recreate the historical API calls or independently regrade them.

From the repository root, run `python -I -B competition/assay_lab/results/pilot/check_pilot.py`. The [release comparison](../README.md) uses a different protocol.

