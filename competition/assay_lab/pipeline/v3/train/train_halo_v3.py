"""Halo 1.3.0 SFT for V3 (runs inside the Modal container, cwd /workspace). A copy of assay_lab/modal/train_halo.py (JM's trainer) with
only the V3 schedule changes (W8; unified diff in TRAINER_DIFF.txt):
  1. dataset = the V3 SFT file(s) under assay_lab/v3/train/ (asserted);
  2. cosine over 3 passes: max_steps = 6 x save_steps from schedule_v3.plan(rows) (the recipe's num_train_epochs is overridden by max_steps;
     the recipe's lr_scheduler_type cosine then spans max_steps);
  3. step-based saves at 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 passes: save_strategy steps, save_steps = ceil(updates_per_pass / 2),
     save_total_limit 7 (keeps all six); at the end every checkpoint is asserted to exist with an adapter, as is global_step == max_steps == plan;
  4. the row count the plan uses is counted from the data files (optional expect_rows=N asserts it). This does NOT detect rows Halo drops
     for exceeding max_length (max_steps is fixed, so global_step == max_steps still holds): the no-drop gate is TOKENS.json
     (rows_over_3072 == 0 for these files' sha256), checked by mkspec_v3.py's READY_TO_LAUNCH;
  5. the Halo stage's wall-clock limit is an argument (limit_s=N, default 6 h) instead of 3,300 s, because V3 trains for hours.
Recipe: Codex's overnight_assay/recipe.yaml UNCHANGED except dataset, output_dir, seed, max_length (prereg) and the schedule above.
Smoke (plumbing only) adds max_steps=2, warmup 0, grad accumulation 1, logging every step, on the first 16 rows of the dataset.
Afterwards the adapter is verified (finite weights, nonzero LoRA B, final step == max_steps, finite positive losses).
Halo's sft.py is run through halo_dump_sft.py, which only records the first collated examples (input_ids, labels) to <out>/collator_dump.jsonl.
Usage: python train_halo_v3.py <out_dir> <seed> <max_length> <data1.jsonl[,data2.jsonl]> [smoke] [expect_rows=N] [limit_s=N]"""
import json, math, os, selectors, signal, subprocess, sys, time
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from schedule_v3 import plan as v3_plan  # noqa: E402

RECIPE = "/workspace/participant/halo-assay-investigator/overnight_assay/recipe.yaml"
CHAT = "/workspace/participant/halo-assay-investigator/overnight_assay/chat.jinja"


def run(cmd, limit, stall=300):
    print("Starting", cmd, flush=True)
    start = last = time.monotonic()
    with subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True) as proc:
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if sel.select(timeout=5):
                        block = os.read(proc.stdout.fileno(), 8192)
                        if not block:
                            break
                        sys.stdout.buffer.write(block); sys.stdout.buffer.flush()
                        last = time.monotonic()
                    if time.monotonic() - start > limit or time.monotonic() - last > stall:
                        raise TimeoutError("Timed out or stalled: " + str(cmd))
            if proc.wait(timeout=30):
                raise RuntimeError("Stage failed: " + str(cmd))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()


def main():
    out, seed, max_length, data = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
    opts = dict(x.split("=", 1) for x in sys.argv[5:] if "=" in x)
    smoke = "smoke" in sys.argv[5:]
    limit_s = int(opts.get("limit_s", 6 * 3600))
    for d in data:
        assert "final" not in d and Path(d).is_file(), d
        assert Path(d).resolve().is_relative_to("/workspace/participant/halo-assay-investigator/assay_lab/v3/train"), f"not a V3 SFT file: {d}"
    n_rows = sum(1 for d in data for x in Path(d).read_text().splitlines() if x.strip())
    assert "expect_rows" not in opts or int(opts["expect_rows"]) == n_rows, (opts.get("expect_rows"), n_rows)
    sched = v3_plan(n_rows)
    steps = None if smoke else sched["max_steps"]
    cfg = yaml.safe_load(Path(RECIPE).read_text())
    cfg.update(model_name_or_path="/vol/qwen3-8b", chat_template=CHAT, dataset=data, output_dir=out, seed=seed, max_length=max_length)
    if smoke:
        rows = Path(data[0]).read_text().splitlines()[:16]
        sp = Path("/tmp/smoke16.jsonl"); sp.write_text("\n".join(rows) + "\n")
        cfg.update(dataset=[str(sp)], max_steps=2, warmup_steps=0, gradient_accumulation_steps=1, logging_steps=1,
                   per_device_train_batch_size=8, save_strategy="steps", save_steps=2)
    if steps:
        cfg.update(max_steps=steps, save_strategy="steps", save_steps=sched["save_steps"], save_total_limit=len(sched["checkpoints"]) + 1)
    print("V3_SCHEDULE", json.dumps(sched), flush=True)
    meta = Path(out + "_meta"); meta.mkdir(parents=True, exist_ok=True)
    assert not Path(out).exists() or not any(Path(out).iterdir()), f"{out} exists and is not empty"
    cp = meta / "halo_config.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    print("CONFIG", json.dumps(cfg), flush=True)
    os.environ["COLLATOR_DUMP"] = str(meta / "collator_dump.jsonl")
    os.environ["DUMP_N"] = "16" if smoke else "32"
    Path(os.environ["COLLATOR_DUMP"]).unlink(missing_ok=True)
    run([sys.executable, "/workspace/participant/halo-assay-investigator/assay_lab/modal/halo_dump_sft.py", str(cp)], 900 if smoke else limit_s)
    import torch
    from safetensors import safe_open
    ck = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    path = ck[-1] if ck else Path(out)
    if not (path / "adapter_model.safetensors").is_file():
        path = Path(out)
    state_p = path / "trainer_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else None
    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        bn = 0.0
        for k in keys:
            t = f.get_tensor(k)
            assert torch.isfinite(t).all(), k
            if "lora_B" in k:
                bn += t.float().norm().item()
    assert len(keys) > 10 and bn > 0, "LoRA B zero"
    losses = [r["loss"] for r in (state or {}).get("log_history", []) if "loss" in r]
    if state:
        assert state["global_step"] == state["max_steps"], (state["global_step"], state["max_steps"])
        assert steps is None or state["max_steps"] == steps, (state["max_steps"], steps)
        assert losses and all(math.isfinite(x) and x > 0 for x in losses)
    saved = {}
    if steps:
        assert state and state["global_step"] == state["max_steps"] == sched["max_steps"], (state and state["global_step"], sched)
        for s in sched["checkpoints"]:
            cdir = Path(out) / f"checkpoint-{s}"
            assert (cdir / "adapter_model.safetensors").is_file(), f"missing checkpoint {cdir}"
            with safe_open(str(cdir / "adapter_model.safetensors"), framework="pt") as f:
                ks = list(f.keys())
                cb = sum(f.get_tensor(k).float().norm().item() for k in ks if "lora_B" in k)
            saved[s] = {"n_tensors": len(ks), "lora_B_norm_sum": cb, "passes": round(s / sched["updates_per_pass"], 4)}
        assert all(s in saved for s in sched["required_checkpoints"]), (sorted(saved), sched["required_checkpoints"])
    summary = {"adapter": str(path), "n_tensors": len(keys), "lora_B_norm_sum": bn, "global_step": state and state["global_step"],
               "max_steps": state and state["max_steps"], "loss_first": losses[:3], "loss_last": losses[-3:], "seed": seed, "max_length": max_length,
               "data": data, "v3_schedule": sched, "rows": n_rows, "checkpoints": saved}
    (meta / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print("TRAIN_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
