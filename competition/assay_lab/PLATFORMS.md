# Methods Reader · platform use

The [submission summary](../SUBMISSION.md) describes the measured result. The [manifest](../submission.yaml) records training, evaluation and development usage. Times for separate jobs can overlap. Service usage is reported for the named runs.

## Modal

We trained r3 on eight H200s in 446.5 seconds of container time. Ten two-GPU jobs used about 8.6 GPU-hours to test agreement with a teacher. Four two-GPU jobs used about 6.7 GPU-hours for the original server comparison. CPU functions coordinated requests and later verification.

[Training](pipeline/methods_train/train/lab_train.py#L29-L38) · [Server study](pipeline/methods_train/submit_nemotron/evalrun/lab_evalrun.py#L47-L58)

## Baseten

Nemotron 3 Ultra produced candidate training answers for 2,550 claims under two prompt formats in 5,103 calls. We made another 1,381 development calls. The final training set contains 704 examples.

[Model API](pipeline/gateA/baseten/gatea_baseten_modal.py#L44-L80) · [Targets](pipeline/corpus2_pool/teacher_labels.py)

## Nebius Token Factory

To build structured inputs, gpt-oss-120b extracted fields in 13,954 training and 3,308 evaluation requests. Nemotron 3 Ultra supplied reference labels and a cross-provider agreement check in 7,005 further requests.

[Training extraction](pipeline/corpus2/code/nebius_corpus2_modal.py#L26-L53) · [Evaluation extraction](pipeline/casestudy/code/nebius_cs_modal.py#L26-L57) · [Agreement check](pipeline/scale1/nebius/scale1_nebius_modal.py#L49-L86)

## White Circle

We tested whether a policy detected contradictions against a quote. Rate limits left 22 of 80 checks unscored and sensitivity fell short. A slower rerun scored all 80. We kept the failed first result. An earlier grader test used eight decisions. These checks supplied no training reward.

[Calibration](pipeline/sftv2/wc_calib.py) · [Paced rerun](pipeline/sftv2/cleanup/wc_rerun.py)

## Hugging Face

The Hub stores the model and both datasets. The paired comparison took 2,558.1 seconds on two H200s after two starts without scores. Other checks used a CPU job, two dual-H200 jobs and four single-H200 jobs. A later source and format check used two H200s for 646.0 seconds after a 75.8-second failed start.

[Training config](train/methods-lightning-r3.yaml) · [Evaluation code](methods_eval/run_eval.py)

## Lovable


[Article](https://assay-investigator.lovable.app/methods-reader/index.html) · [Showcase code](https://github.com/kshitijg92/assay-investigator) · [Interactive case](https://assay-investigator.lovable.app/play/index.html#paper)

Lovable hosts The Assay Investigator, a shared showcase with two articles. Both entries together used 9.9 build credits, including 6.3 for the initial showcase, 3.0 for this edition and 0.6 for the homepage correction. The Footnote includes a 242-second film, a six-chapter comic and a three-round playable case. Readers decide which findings count as independent measurements and which results belong in the database. Interactive figures show the recorded results. The playable case runs without live inference.

## Scope

The [comparison](results/README.md) distinguishes earlier development from the paired release measurement. The hosted cases illustrate recorded decisions. They do not run an inference endpoint.
