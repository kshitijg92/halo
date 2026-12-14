"""Halo 1.3.0 SFT for Stage 1 (runs inside the Modal container, cwd /workspace).
Recipe: Codex's overnight_assay/recipe.yaml UNCHANGED except dataset, output_dir, seed, max_length (prereg). Smoke adds max_steps=2,
warmup 0, grad accumulation 1, logging every step, on the first 16 rows of the dataset.
Afterwards the adapter is verified (finite weights, nonzero LoRA B, final step == max_steps, finite positive losses).
Halo's sft.py is run through halo_dump_sft.py, which only records the first collated examples (input_ids, labels) to <out>/collator_dump.jsonl.
Growth repair batch (PREREG_GROWTH_REPAIR_2026-12-04): optional 5th argument max_steps=N sets Halo/HF max_steps=N (it overrides the
recipe's num_train_epochs; the cosine schedule then spans N updates) and saves one checkpoint at step N (save_strategy steps,
save_steps N) instead of one per epoch. Nothing else changes; the run asserts global_step == max_steps == N.
Usage: python train_halo.py <out_dir> <seed> <max_length> <data1.jsonl[,data2.jsonl]> [smoke|max_steps=N]"""
import json, math, os, selectors, signal, subprocess, sys, time
from pathlib import Path
import yaml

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
    smoke = len(sys.argv) > 5 and sys.argv[5] == "smoke"
    steps = int(sys.argv[5].split("=", 1)[1]) if len(sys.argv) > 5 and sys.argv[5].startswith("max_steps=") else None
    for d in data:
        assert "final" not in d and Path(d).is_file(), d
    cfg = yaml.safe_load(Path(RECIPE).read_text())
    cfg.update(model_name_or_path="/vol/qwen3-8b", chat_template=CHAT, dataset=data, output_dir=out, seed=seed, max_length=max_length)
    if smoke:
        rows = Path(data[0]).read_text().splitlines()[:16]
        sp = Path("/tmp/smoke16.jsonl"); sp.write_text("\n".join(rows) + "\n")
        cfg.update(dataset=[str(sp)], max_steps=2, warmup_steps=0, gradient_accumulation_steps=1, logging_steps=1,
                   per_device_train_batch_size=8, save_strategy="steps", save_steps=2)
    if steps:
        cfg.update(max_steps=steps, save_strategy="steps", save_steps=steps)
    meta = Path(out + "_meta"); meta.mkdir(parents=True, exist_ok=True)
    assert not Path(out).exists() or not any(Path(out).iterdir()), f"{out} exists and is not empty"
    cp = meta / "halo_config.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    print("CONFIG", json.dumps(cfg), flush=True)
    os.environ["COLLATOR_DUMP"] = str(meta / "collator_dump.jsonl")
    os.environ["DUMP_N"] = "16" if smoke else "32"
    Path(os.environ["COLLATOR_DUMP"]).unlink(missing_ok=True)
    run([sys.executable, "/workspace/participant/halo-assay-investigator/assay_lab/modal/halo_dump_sft.py", str(cp)], 900 if smoke else 3300)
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
    summary = {"adapter": str(path), "n_tensors": len(keys), "lora_B_norm_sum": bn, "global_step": state and state["global_step"],
               "max_steps": state and state["max_steps"], "loss_first": losses[:3], "loss_last": losses[-3:], "seed": seed, "max_length": max_length,
               "data": data}
    (meta / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print("TRAIN_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
