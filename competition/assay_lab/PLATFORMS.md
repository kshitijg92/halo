# Assay Lab · platform use

The [submission summary](../SUBMISSION.md) describes the measured result. The [manifest](../submission.yaml) records training, evaluation and development usage. Times for separate jobs can overlap. Service usage is reported for the named runs.

## Hugging Face

The Hub stores the adapter and datasets. Four single-H200 Jobs covered the refit, paired evaluation and two diagnostics, totaling 12,425.4 seconds including setup. Five later single-H200 jobs tested a second fit and its limits, totaling another 10,844.9 seconds across jobs.

[Training config](train/qwen3-8b-assay-v3c-lora.yaml) · [Evaluation code](run_eval.py)

## Modal

Six historical H100 jobs used 4.48 GPU-hours for the earlier fit, tool targets and checks. We kept 1,993 rehearsal targets in V3C. CPU functions also coordinated the later Jobs runs.

[GPU job](pipeline/v3/train/lab_v3.py#L143-L160)

## Nebius Token Factory

We used 19,556 requests to write and check claims before filtering, 1,180 for tool rehearsal and 605 for a separate test. We varied the wording so one phrasing would be less useful as a shortcut.

[Wording](pipeline/v3/wording/nebius_modal.py#L34-L68) · [Tool rehearsal](pipeline/v3/tooluse_fix/nebius_tooluse_modal.py#L36-L68) · [Independent set](pipeline/v3/indep/nebius_indep_modal.py#L32-L68)

## Firecrawl

We spent 250 credits scouting public sources and ranked 12 candidates. We also used about 806 credits by balance change to look for published claims for a case study. Neither search supplied release training or evaluation rows.

[Source search](pipeline/sources/fc_code/fc_run.py#L25-L65) · [Credit log](pipeline/sources/FIRECRAWL_LOG.md#L9-L20) · [Case study](pipeline/casestudy/code/fc_run_cs.py#L30-L72)

## Baseten

We ran a historical comparison against V3 with 11,207 model calls and 207 smoke calls. The panel used gpt-oss-120b, DeepSeek-V4-Pro-0813 and Nemotron 3 Ultra. V3C was evaluated separately.

[Comparison panel](pipeline/eval/references/baseten/panel_modal.py#L46-L84) · [Model IDs](pipeline/eval/references/baseten/providers.py#L41-L52)

## OpenRouter

We used three open models to test the first task design. The API logged 1,602 responses costing about $1.13. In one test, 94 of 120 programming attempts crashed. In another, both the primary model and teacher solved all 32 pairs. That helped us choose fixed actions and a separate evidence check. This was an early pilot.

[API client](results/pilot/openrouter_client.py) · [Pilot results](results/pilot/README.md) · [Usage totals](results/pilot/usage.json)

## Lovable


[Article](https://assay-investigator.lovable.app/assay-lab/index.html) · [Showcase code](https://github.com/kshitijg92/assay-investigator) · [Interactive case](https://assay-investigator.lovable.app/play/index.html#page)

Lovable hosts The Assay Investigator, a shared showcase with two articles. Both entries together used 9.9 build credits, including 6.3 for the initial showcase, 3.0 for this edition and 0.6 for the homepage correction. The Missing Page includes a 216-second film, a five-page comic and a three-round playable case. Readers compare paired reports and decide which verdicts still depend on the missing page. Interactive figures show the recorded results. The playable case runs without live inference.

## Other development references

For a separate historical development comparison, Tinker served untuned Inkling 2 Mini and Small for 9,590 response records and 2,069 follow-up records. Neither reference was post-trained for this entry.

Development references only. OpenRouter served qwen/qwen3.5-9b, qwen/qwen3-vl-8b-instruct and openai/gpt-oss-120b. Tinker served thinkingmachines/Inkling-2-Mini:peft:65536:free and thinkingmachines/Inkling-2-Small. The Baseten comparison included deepseek-ai/DeepSeek-V4-Pro-0813 and nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B. These are API model IDs. Exact hosted revisions were unavailable.

## Scope

The [comparison](results/README.md) distinguishes earlier development from the paired release measurement. The hosted cases illustrate recorded decisions. They do not run an inference endpoint.
