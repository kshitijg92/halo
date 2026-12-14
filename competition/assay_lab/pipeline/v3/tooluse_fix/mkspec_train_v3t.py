"""V3T step 7 (local, PREPARED; nothing is launched): the training YAMLs and the Modal spec for V3T s20261202.

Recipe = V3's, by construction and by check:
  1. The manifest's YAML (submission/halo/competition/assay_lab/train/qwen3-8b-assay-v3-lora.yaml, what run.command trains) is asserted
     equal, key for key, to the config V3's trainer passed to Halo (overnight_assay/recipe.yaml + train_halo_v3.py's updates for 11,991 rows)
     except the four location keys (model_name_or_path, dataset, chat_template, output_dir); both chat.jinja files are byte-identical.
  2. train/qwen3-8b-assay-v3t-lora.yaml (the manifest form for V3T) = the manifest YAML with only dataset, max_steps, save_steps and
     output_dir changed (the step count follows the row count: schedule_v3.plan(rows)).
  3. train/qwen3-8b-assay-v3t-lora.modal.yaml (what runs on Modal) = (2) with the location keys set for the container (/vol/qwen3-8b, the
     local v3t_sft.jsonl path, overnight_assay/chat.jinja, /vol/runs/V3T_s20261202). It is asserted equal to what train_halo_v3.py would
     build for the same data, seed 20261202 and max_length 3072 (so the copied-trainer route and the literal-command route are one config).
Spec (spec_train_v3t.json): train_v3t_check.py pre -> `python scripts/training/sft.py <modal yaml>` in /workspace (the manifest's command,
unchanged, on the Halo 1.3.0 image V3 used) -> train_v3t_check.py post. Cost from V3 seed 1's measured training step (8,086.8 s for
2,250 updates over 11,991 rows, 15,852,010 row tokens per pass), scaled by padded tokens per pass (micro-batches of 4, padded to the
longest row, simulated with seeded shuffles of the real row lengths).
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B mkspec_train_v3t.py [--data v3t_sft.jsonl]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3t_common as V  # noqa: E402
sys.path.insert(0, str(V.ROOT / "assay_lab/v3/train"))
from schedule_v3 import plan  # noqa: E402

COMP = V.ROOT / "submission/halo/competition/assay_lab/train/qwen3-8b-assay-v3-lora.yaml"
COMP_CHAT = V.ROOT / "submission/halo/competition/assay_lab/envs/growth/chat.jinja"
RECIPE = V.ROOT / "overnight_assay/recipe.yaml"
LOC = ("model_name_or_path", "dataset", "chat_template", "output_dir")
OUT = "/vol/runs/V3T_s20261202"
SEED, MAXLEN = 20261202, 3072
V3_TRAIN_S, V3_ROWS = 8086.8, 11991   # V3 seed 1 training step (STEP line of train/logs/v3_s20261202.log), rows
USD_H = 4.395                          # V3 lane container rate (spend_v3.py RATE), + 90 s per container


def trainer_cfg(data, out, rows):
    """What assay_lab/v3/train/train_halo_v3.py builds (non-smoke)."""
    cfg = yaml.safe_load(RECIPE.read_text())
    cfg.update(model_name_or_path="/vol/qwen3-8b", chat_template=str(V.CHAT_JINJA), dataset=data, output_dir=out, seed=SEED, max_length=MAXLEN)
    s = plan(rows)
    cfg.update(max_steps=s["max_steps"], save_strategy="steps", save_steps=s["save_steps"], save_total_limit=len(s["checkpoints"]) + 1)
    return cfg


def padded_tokens(lens, seeds=5):
    tot = []
    for sd in range(seeds):
        x = list(lens)
        random.Random(sd).shuffle(x)
        tot.append(sum(max(x[i:i + 4]) * len(x[i:i + 4]) for i in range(0, len(x), 4)))
    return sum(tot) / len(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "v3t_sft.jsonl"))
    ap.add_argument("--manifest", default=str(HERE / "V3T_SFT_MANIFEST.json"))
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args()
    data = str(Path(a.data).resolve())
    man = json.loads(Path(a.manifest).read_text())
    assert V.sha_file(data) == man["sha256"], "data differs from its manifest"
    rows = man["rows"]
    comp = yaml.safe_load(COMP.read_text())
    assert V.sha_file(COMP_CHAT) == V.sha_file(V.CHAT_JINJA)
    v3cfg = trainer_cfg(["v3_sft.jsonl"], "/vol/runs/V3_s20261202", V3_ROWS)
    diff = sorted(k for k in set(comp) | set(v3cfg) if comp.get(k, "<absent>") != v3cfg.get(k, "<absent>"))
    assert diff == sorted(LOC), f"manifest YAML differs from V3's trainer config beyond the location keys: {diff}"
    s = plan(rows)
    assert s["updates_per_pass"] % 2 == 0 and s["total_passes"] == 3.0, s
    manifest_form = dict(comp, dataset=["TODO-hf-user/assay-lab-train-v3t@train"], max_steps=s["max_steps"], save_steps=s["save_steps"],
                         output_dir="outputs/assay-lab-v3t-s20261202")
    modal_form = dict(manifest_form, model_name_or_path="/vol/qwen3-8b", dataset=[data], chat_template=str(V.CHAT_JINJA), output_dir=OUT)
    assert modal_form == trainer_cfg([data], OUT, rows), "modal YAML differs from what train_halo_v3.py would build"
    od = Path(a.out_dir) / "train"
    od.mkdir(parents=True, exist_ok=True)
    head = (f"# V3T s20261202: V3's Halo SFT recipe on V3's 11,991 rows + {rows - V3_ROWS} tool-use rehearsal rows ({rows} rows, "
            f"{s['max_steps']} updates = 3.0 passes). Written by assay_lab/v3/tooluse_fix/mkspec_train_v3t.py.\n")
    mp = od / "qwen3-8b-assay-v3t-lora.yaml"
    mp.write_text(head + "# Manifest form: equal to competition/assay_lab/train/qwen3-8b-assay-v3-lora.yaml except dataset, max_steps, save_steps, "
                  "output_dir.\n# Launch from the Halo repo root: python scripts/training/sft.py <this file>\n" + yaml.safe_dump(manifest_form, sort_keys=False))
    yp = od / "qwen3-8b-assay-v3t-lora.modal.yaml"
    yp.write_text(head + "# Modal form: the manifest form with the container's locations (model, dataset, chat_template, output_dir).\n"
                  + yaml.safe_dump(modal_form, sort_keys=False))
    chk = str(HERE / "train_v3t_check.py")
    common = ["--yaml", str(yp), "--data-sha", man["sha256"], "--rows", str(rows)]
    # time: V3's measured training step scaled by padded tokens per pass
    lens_v3 = None
    lens = []
    if "tokens" in man:
        H = V.halo()
        for x in Path(data).read_text().splitlines():
            lens.append(len(H.encode(json.loads(x)["messages"])[1]))
        meta = [json.loads(x) for x in Path(data + ".meta.jsonl").read_text().splitlines()]
        lens_v3 = [n for n, m in zip(lens, meta) if m["source"] == "v3"]
    ratio = padded_tokens(lens) / padded_tokens(lens_v3) if lens_v3 else None
    est_train = V3_TRAIN_S * ratio if ratio else None
    limit = int(round((est_train or 10000) * 1.25 / 100.0) * 100)
    spec = [{"cmd": ["PY", "-u", "-I", "-B", chk, "pre", *common], "cwd": "/workspace", "limit": 300, "stall": 240},
            {"cmd": ["PY", "scripts/training/sft.py", str(yp)], "cwd": "/workspace", "limit": limit, "stall": 600},
            {"cmd": ["PY", "-u", "-I", "-B", chk, "post", *common], "cwd": "/workspace", "limit": 600, "stall": 300}]
    for st in spec:
        for c in st["cmd"]:
            assert "final" not in c and "/sealed/" not in c, c
    sp = Path(a.out_dir) / "spec_train_v3t.json"
    sp.write_text(json.dumps(spec, indent=1) + "\n")
    # file closure inside the image: lab_v3.py FILES already carries overnight_assay/chat.jinja and recipe.yaml; train_v3t_check.py also
    # imports assay_lab/v3/train/schedule_v3.py (not in FILES, MINE or any other list), so it is added here.
    extra = [str(Path(p).resolve().relative_to(V.ROOT)) for p in (data, chk, yp, V.ROOT / "assay_lab/v3/train/schedule_v3.py")]
    (Path(a.out_dir) / "extra_files_train_v3t.txt").write_text(",".join(extra))
    est_c = (est_train or 0) + 150 + 120
    meta_out = {"tool": "assay_lab/v3/tooluse_fix/mkspec_train_v3t.py", "tool_sha256": V.sha_file(__file__),
                "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
                "data": str(Path(data).relative_to(V.ROOT)), "data_sha256": man["sha256"], "rows": rows, "schedule": s,
                "manifest_yaml_vs_v3_trainer_config": "equal except " + ", ".join(LOC),
                "modal_yaml_equals_train_halo_v3_config": True, "files_sha256": {e: V.sha_file(V.ROOT / e) for e in extra},
                "spec_sha256": V.sha_file(sp), "app": "assay-lab-v3-tooluse-fix-train", "label": "v3_tooluse_fix_train_v3t", "output": OUT,
                "estimate": {"basis": f"V3 seed 1 training step {V3_TRAIN_S} s for {V3_ROWS} rows; scaled by padded tokens per pass",
                             "padded_token_ratio_vs_v3": round(ratio, 4) if ratio else None,
                             "train_s": round(est_train) if est_train else None, "container_s": round(est_c) if est_train else None,
                             "usd": round((est_c + 90) / 3600 * USD_H, 2) if est_train else None, "train_step_limit_s": limit}}
    (Path(a.out_dir) / "spec_train_v3t.meta.json").write_text(json.dumps(meta_out, indent=1) + "\n")
    print(json.dumps(meta_out, indent=1))


if __name__ == "__main__":
    main()
