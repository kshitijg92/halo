"""Runs Halo's scripts/training/sft.py UNCHANGED (runpy, same argv), after wrapping the __call__ of Halo's padded completion-only collator
(halo.data.collators.padded.DataCollatorForCompletionOnlyLM, the one select_data_collator picks for this recipe) so the first DUMP_N
collated examples (input_ids without padding, labels) are written to $COLLATOR_DUMP. Training itself is unaffected (the wrapper returns the
collator's own batch). Used to confirm, on Halo's own tokenization and masking, that each row's prompt tokens equal the runner's eval
prompt and that loss falls only on the target reply plus its end-of-turn token."""
import json
import os
import runpy
import sys

DUMP = os.environ.get("COLLATOR_DUMP")
DUMP_N = int(os.environ.get("DUMP_N", "64"))
sys.path.insert(0, "/workspace")
if DUMP:
    import halo.data.collators.padded as P
    cls = P.DataCollatorForCompletionOnlyLM
    orig = cls.__call__
    state = {"n": 0}

    def wrapped(self, features, *a, **k):
        batch = orig(self, features, *a, **k)
        if state["n"] < DUMP_N:
            try:
                ids, labels = batch["input_ids"], batch["labels"]
                am = batch.get("attention_mask")
                with open(DUMP, "a") as f:
                    for i in range(ids.shape[0]):
                        keep = am[i].bool() if am is not None else (ids[i] == ids[i])
                        f.write(json.dumps({"input_ids": ids[i][keep].tolist(), "labels": labels[i][keep].tolist(),
                                            "padded_len": int(ids.shape[1])}) + "\n")
                        state["n"] += 1
            except Exception as e:  # noqa: BLE001
                print("COLLATOR_DUMP failed", repr(e), flush=True)
        return batch
    cls.__call__ = wrapped
    print("COLLATOR_DUMP armed on", cls, flush=True)
sys.argv = ["scripts/training/sft.py"] + sys.argv[1:]
runpy.run_path("/workspace/scripts/training/sft.py", run_name="__main__")
