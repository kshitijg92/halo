# Preflight correction before training

At 22:23 UTC on December 13 the initial label check failed. No V3D training had started. The draft marker matched 5,147 prior assistant strings embedded in 2,853 user inputs. They are quoted context from earlier turns. The proposed header alone would supervise them too. The original V3C marker excluded these historical quotations.

The original hypothesis that the trainer masks the marker was also incorrect. Halo v1.3.0's padded collator includes it. The source is [completion_spans.py](https://github.com/whitecircle/halo/blob/v1.3.0/halo/data/completion_spans.py). The base data already supervised empty delimiters.

Keep the opening delimiter in the marker. Preserve the exact training render on every original example. Only on the 1,953 new examples, use the generator's short, checkable statements such as an arithmetic equality inside the structural delimiters. They are program outputs and part of the released training data. The same visible answers follow. This supplies nonempty examples of the transition back to an answer. The train-only template is separate from both evaluation templates. No recovery of a particular internal process can be inferred.

All gate definitions, sample sizes and model hyperparameters in [the original plan](DECISION.md) stand. This correction supersedes the first paragraph's description of the label mask and the proposed empty blocks on the practice examples.
