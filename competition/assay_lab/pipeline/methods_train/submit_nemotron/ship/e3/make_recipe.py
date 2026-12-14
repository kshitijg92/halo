"""Port r3's recipe (methods_train/configs/methods-lightning-r3.modal.yaml) to manifest form, and derive the E3 smoke recipe.

Writes (in this directory):
- methods-lightning-r3.manifest.yaml  r3's file with three values changed by exact line replacement (key order, quoting and the
  multi-line assistant_message_template stay byte-identical): model_name_or_path -> the Hub id, dataset -> the HF dataset id,
  output_dir -> a path that exists on the judges' machine. Header comments rewritten. It goes in the submission at RUN_CONFIG.
- methods-lightning-r3.smoke.yaml     the manifest file with ONLY the dataset item replaced by the local copy of the staged
                                      HF-form file (a private HF dataset cannot be read from the Modal workspace).
- CONFIG_DIFF.json                    key-level diffs (PyYAML): r3 -> manifest, manifest -> smoke; and the run.command strings.
Usage: python3 -I -B make_recipe.py [--check]"""
import hashlib
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = "/workspace/participant/halo-assay-investigator/assay_lab/methods_train/configs/methods-lightning-r3.modal.yaml"
R3_SHA256_PREFIX = None  # filled from the file; recorded in CONFIG_DIFF.json
HUB_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
HUB_MODEL_SHA = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"   # Hub main on Dec 8 23:23 PST = the volume copy's download commit
HF_DATASET = "TODO-hf-user/assay-lab-methods-train-nemotron"
SMOKE_DATA = "/data/assay-lab-methods-train-nemotron/train.jsonl"   # baked into the E3 image; sha256-checked before training
OUTPUT_DIR = "outputs/methods-lightning-r3-s20261215"
RUN_CONFIG = "competition/assay_lab/train/methods-lightning-r3.yaml"   # provisional path in the submission branch
RUN_COMMAND = f"torchrun --nproc_per_node=8 scripts/training/sft.py {RUN_CONFIG}"

HEADER = f"""# Methods reader, Nemotron 3.5 Lightning 30B-A3B + LoRA, run r3 (manifest form). Equal to the r3 recipe that trained the
# submitted checkpoint (assay_lab/methods_train/configs/methods-lightning-r3.modal.yaml) except model_name_or_path (Hub id), model_revision (pinned commit),
# dataset (HF dataset id) and output_dir. Seed, data order and every training key are r3's.
# Base: submission/halo/examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml (sha256 7b3e7556c339d994...); keys changed: dataset, eval_steps, eval_strategy, gradient_accumulation_steps, num_train_epochs, output_dir, report_to, save_steps, save_strategy, seed, test_size, warmup_steps; removed: eval_steps
# packed: steps come from the tokenized data (2 epochs, 66 steps on 8 GPUs); the only save is the trainer's last-step save (save_strategy steps, save_steps above any step count), a folded ~59 GiB checkpoint
# Run: {RUN_COMMAND}
"""


# Coordinator, Dec 9 00:2x: pin the Hub commit the volume copy equals (BASE_HUB_MATCH.json), so a later rerun cannot
# pick up a moved main. Halo applies model_revision to the model only (model_setup.py; data_setup.py probes the model).
HUB_REV = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def build():
    src = open(R3).read()
    lines = src.splitlines(keepends=True)
    head_n = 0
    while lines[head_n].startswith("#"):
        head_n += 1
    body = "".join(lines[head_n:])
    repl = [
        ("model_name_or_path: /vol/nemotron-3.5-lightning-30b-a3b-bf16\n", f"model_name_or_path: {HUB_MODEL}\nmodel_revision: {HUB_REV}\n"),
        ("- /workspace/participant/halo-assay-investigator/assay_lab/methods_train/data_r3/sft_extract_reasoning_open_train.jsonl\n",
         f"- {HF_DATASET}@train\n"),
        ("output_dir: /vol/runs/METHODS_lightning_r3_s20261215\n", f"output_dir: {OUTPUT_DIR}\n"),
    ]
    for a, b in repl:
        assert body.count(a) == 1, a
        body = body.replace(a, b)
    manifest = HEADER + body
    smoke_line_a, smoke_line_b = f"- {HF_DATASET}@train\n", f"- {SMOKE_DATA}\n"
    assert manifest.count(smoke_line_a) == 1
    smoke = manifest.replace(smoke_line_a, smoke_line_b)
    return src, manifest, smoke


def key_diff(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a:
            out.append({"key": k, "change": "added", "new": b[k]})
        elif k not in b:
            out.append({"key": k, "change": "removed", "old": a[k]})
        elif a[k] != b[k]:
            out.append({"key": k, "change": "changed", "old": a[k], "new": b[k]})
    return out


def main():
    src, manifest, smoke = build()
    y_r3, y_m, y_s = yaml.safe_load(src), yaml.safe_load(manifest), yaml.safe_load(smoke)
    d1, d2 = key_diff(y_r3, y_m), key_diff(y_m, y_s)
    assert [d["key"] for d in d1] == ["dataset", "model_name_or_path", "model_revision", "output_dir"], d1
    assert [d["key"] for d in d2] == ["dataset"], d2
    assert y_m["seed"] == y_r3["seed"] == 20261215
    report = {
        "r3_recipe": R3, "r3_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "smoke_sha256": hashlib.sha256(smoke.encode()).hexdigest(),
        "r3_to_manifest": d1, "manifest_to_smoke": d2,
        "unchanged_keys": sorted(k for k in y_r3 if k not in {d["key"] for d in d1}),
        "hub_model": HUB_MODEL, "hub_model_main_sha_at_build": HUB_MODEL_SHA,
        "run_config_path": RUN_CONFIG, "run_command": RUN_COMMAND,
        "smoke_cli_overrides": ["--max_steps=2", "--output_dir=<scratch dir on the volume>"],
        "notes": ["The r3 run used `python -m torch.distributed.run --nproc_per_node=8 scripts/training/sft.py <recipe>`; "
                  "`torchrun` is the same module's console entry and the form Halo's AGENTS.md documents for multi-GPU.",
                  "No model_revision key: r3 had none and adding one would change the recipe; Hub main = "
                  f"{HUB_MODEL_SHA} at build time (open question in HANDBACK)."],
    }
    files = {"methods-lightning-r3.manifest.yaml": manifest, "methods-lightning-r3.smoke.yaml": smoke}
    if "--check" in sys.argv:
        ok = all(open(os.path.join(HERE, n)).read() == t for n, t in files.items())
        print(json.dumps({"staged_equals_rebuild": ok}))
        sys.exit(0 if ok else 1)
    for n, t in files.items():
        with open(os.path.join(HERE, n), "w") as f:
            f.write(t)
    with open(os.path.join(HERE, "CONFIG_DIFF.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("r3_to_manifest", "manifest_to_smoke", "run_command", "manifest_sha256",
                                             "smoke_sha256")}, indent=1))


if __name__ == "__main__":
    main()
