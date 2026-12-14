"""Halo YAMLs for the Methods reader (build only: this writes files, it launches nothing).

Each config is a Halo recipe from the read-only clone (or V3T's shipped YAML) with a stated set of keys changed:
  qwen3_8b            V3T's Modal YAML (v3/tooluse_fix/train/qwen3-8b-assay-v3t-s2-lora.modal.yaml), answer-only targets, V3T's chat.jinja
  qwen3_8b_reasoning  the same with Halo's qwen3-native.jinja (renders reasoning_content in <think>) and the plain assistant marker
  lightning           examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml (8 GPUs, ep8, packed 16,384), num_train_epochs 2;
                      dataset = make_sft's train file with no replay (V3T's replay rows are Qwen outputs; see STUDENTS.md)
  ministral3_8b       examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml retargeted to the 8B (regex LoRA, [/INST] marker)
  grpo_qwen3_8b       examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml (the dense 8B offline recipe) on the merged
                      Qwen SFT checkpoint, with a fresh LoRA (reference = the SFT model, scored live with adapters off)
  grpo_lightning      examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml on the folded SFT save
Two forms each: `modal` (container paths on the Modal volume, as V3T's .modal.yaml) and `manifest` (hub ids and paths
relative to the Halo repo root, as competition/assay_lab/train/*.yaml; TODO-* dataset ids as in the entry's drafts).
Checks (selftest and every build): every key is one Halo declares (top-level key of a clone recipe, or a field in
agent-docs/reference/configuration-reference.md); only the stated keys differ from the base; max_steps is a multiple of save_steps (the
trainer also saves at the last step under save_strategy: steps); the two Qwen templates render the completion span expected after
their assistant_message_template on fake rows, on the V3T replay rows and (with --rows) on real make_sft rows.
Run: python3 -I -B configs/mkconfigs.py build [--mix-manifest MIX.manifest.json --student qwen3_8b --dataset PATH] [--rows SFT.jsonl]
     python3 -I -B configs/mkconfigs.py selftest"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import copy  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import jinja2  # noqa: E402
import jinja2.ext  # noqa: E402
import jinja2.sandbox  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common_mt as C  # noqa: E402

HALO = C.R / "submission/halo"
SEED = 20261215
V3T_MODAL = C.AL / "v3/tooluse_fix/train/qwen3-8b-assay-v3t-s2-lora.modal.yaml"
V3T_MODAL_SHA = "db5865d5bc0a54f30f94539540d0f3d09f7e16e89132d4ad1465d783f876b23f"
V3T_MANIFEST = HALO / "competition/assay_lab/train/qwen3-8b-assay-v3t-lora.yaml"
CHAT_V3T = C.R / "overnight_assay/chat.jinja"
CHAT_V3T_ENTRY = "competition/assay_lab/envs/growth/chat.jinja"      # byte-identical copy in the entry (mkspec_train_v3t.py asserts it)
QWEN_NATIVE = HALO / "jinja-templates/qwen3/qwen3-native.jinja"
MARK_V3T = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
MARK_QWEN = "<|im_start|>assistant\n"
BASES = {
    "lightning": HALO / "examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml",
    "ministral3_8b": HALO / "examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml",
    "grpo_qwen3_8b": HALO / "examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml",
    "grpo_lightning": HALO / "examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml",
}
VOL_MODEL = {"qwen3_8b": "/vol/qwen3-8b",                                   # on the volume since V3 (V3T's YAML)
             "lightning": "/vol/nemotron-3.5-lightning-30b-a3b-bf16",      # TODO download (~63 GB, nvidia open model licence)
             "ministral3_8b": "/vol/ministral-3-8b-instruct-2512-bf16"}    # TODO download (~18 GB, Apache-2.0)
HUB_MODEL = {"qwen3_8b": "Qwen/Qwen3-8B", "lightning": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
             "ministral3_8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16"}
MINISTRAL_LORA = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
QWEN_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
REPLAY_ROWS = 1993
REPLAY_ROW_TOKENS = 1247053
ROW_TOKENS = {"extract": 4470, "extract_reasoning": 5670, "bind": 5070}   # cost_model.py's per-record estimates
PACK_FILL = 0.9                                                         # ASSUMED fill of 16,384-token packed rows


def schedule(rows, per_device=1, grad_accum=16, gpus=1, passes=2):
    """schedule_v3.py's formula (HF Trainer, the last partial accumulation of a pass is a full update); saves every half pass."""
    upp = math.ceil(math.ceil(rows / (per_device * gpus)) / grad_accum)
    half = math.ceil(upp / 2)
    return {"rows": rows, "updates_per_pass": upp, "save_steps": half, "max_steps": 2 * passes * half,
            "save_total_limit": 2 * passes + 1, "passes_actual": round(2 * passes * half / upp, 4)}


def packed_steps(row_tokens, max_length=16384, gpus=8, grad_accum=1, passes=2, fill=PACK_FILL):
    per_pass = math.ceil(row_tokens / (max_length * fill * gpus * grad_accum))
    return {"row_tokens": row_tokens, "updates_per_pass_est": per_pass, "updates_est": passes * per_pass}


def halo_keys():
    """Every key Halo declares, read three ways: top-level keys of the clone's recipes, the keys of V3T's executed YAML and the
    configuration reference's field tables."""
    keys = set()
    for p in sorted((HALO / "examples").rglob("*.yaml")):
        try:
            d = yaml.safe_load(p.read_text())
        except yaml.YAMLError:
            continue
        if isinstance(d, dict):
            keys |= set(d)
    keys |= set(_load(V3T_MODAL))          # V3T's YAML ran on Halo's hopper-1.3.0 image (seed 1 and 2), so its keys parse
    ref = (HALO / "agent-docs/reference/configuration-reference.md").read_text()
    for line in ref.splitlines():
        m = re.match(r"\|\s*((?:`[A-Za-z0-9_]+`\s*/?\s*)+)\|", line)
        if m:
            keys |= set(re.findall(r"`([A-Za-z0-9_]+)`", m.group(1)))
    return keys


def _load(p):
    return yaml.safe_load(Path(p).read_text())


def build_cfg(student, form, dataset=None, rows=None, out_dir=None, sft_checkpoint=None, seed=SEED):
    """(config dict, changed keys, removed keys, base path, notes) for one student and form."""
    modal = form == "modal"
    notes = []
    if student in ("qwen3_8b", "qwen3_8b_reasoning"):
        base_p = V3T_MODAL if modal else V3T_MANIFEST
        base = _load(base_p)
        rows = rows or 5000 + REPLAY_ROWS
        s = schedule(rows)
        reasoning = student.endswith("reasoning")
        upd = {"dataset": [dataset or ("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/data/"
                                       f"mix_qwen3_{'extract_reasoning' if reasoning else 'extract'}.jsonl" if modal
                                       else "TODO-hf-user/assay-lab-methods-train@train")],
               "max_length": 10240 if reasoning else 8192,
               "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16, "warmup_steps": 10,
               "max_steps": s["max_steps"], "save_steps": s["save_steps"], "save_total_limit": s["save_total_limit"],
               "seed": seed, "output_dir": out_dir or (f"/vol/runs/METHODS_{student}_s{seed}" if modal else f"outputs/methods-{student}-s{seed}")}
        if not modal:
            upd["chat_template"] = CHAT_V3T_ENTRY
        if reasoning:
            upd["chat_template"] = str(QWEN_NATIVE) if modal else "jinja-templates/qwen3/qwen3-native.jinja"
            upd["assistant_message_template"] = MARK_QWEN
        notes.append(f"schedule: {s}")
        return base, upd, [], base_p, notes
    if student == "lightning":
        base_p = BASES["lightning"]
        upd = {"model_name_or_path": VOL_MODEL["lightning"] if modal else HUB_MODEL["lightning"],
               "dataset": [dataset or ("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/data/sft_extract_train.jsonl"
                                       if modal else "TODO-hf-user/assay-lab-methods-train-nemotron@train")],
               "test_size": None, "eval_strategy": "no", "num_train_epochs": 2.0, "gradient_accumulation_steps": 1,
               "warmup_steps": 10, "save_strategy": "steps", "save_steps": 100000, "save_total_limit": 1, "seed": seed,
               "output_dir": out_dir or (f"/vol/runs/METHODS_lightning_s{seed}" if modal else f"outputs/methods-lightning-s{seed}"),
               "report_to": "none"}
        rm = ["eval_steps"]
        notes.append("packed: steps come from the tokenized data (2 epochs); the only save is the trainer's last-step save "
                     "(save_strategy steps, save_steps above any step count), a folded ~59 GiB checkpoint")
        return _load(base_p), upd, rm, base_p, notes
    if student == "ministral3_8b":
        base_p = BASES["ministral3_8b"]
        rows = rows or 5000                                  # no replay in the first non-Qwen run
        s = schedule(rows)
        upd = {"model_name_or_path": VOL_MODEL["ministral3_8b"] if modal else HUB_MODEL["ministral3_8b"],
               "dataset": [dataset or ("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/data/sft_extract_train.jsonl"
                                       if modal else "TODO-hf-user/assay-lab-methods-train-ministral@train")],
               "test_size": None, "lora_r": 16, "lora_alpha": 32, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16,
               "num_train_epochs": 2.0, "max_steps": s["max_steps"], "warmup_steps": 10, "max_length": 8192,
               "eval_strategy": "no", "save_strategy": "steps", "save_steps": s["save_steps"], "save_total_limit": s["save_total_limit"],
               "seed": seed, "gradient_checkpointing": True, "report_to": "none", "dataloader_num_workers": 0,
               "output_dir": out_dir or (f"/vol/runs/METHODS_ministral3_8b_s{seed}" if modal else f"outputs/methods-ministral3-8b-s{seed}")}
        rm = ["eval_steps"]
        notes.append(f"schedule: {s}")
        notes.append("rows must carry the pinned system message (make_sft.py --system-prompt): the hub template otherwise injects its "
                     "date-stamped default system prompt")
        return _load(base_p), upd, rm, base_p, notes
    if student == "grpo_qwen3_8b":
        base_p = BASES["grpo_qwen3_8b"]
        upd = {"model_name_or_path": sft_checkpoint or ("/vol/runs/METHODS_qwen3_8b_s20261215/merged" if modal
                                                        else "TODO-hf-user/assay-lab-methods-qwen3-8b-sft"),
               "dataset": [dataset or ("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/data/grpo_qwen3_extract.jsonl"
                                       if modal else "TODO-hf-user/assay-lab-methods-grpo@train")],
               "chat_template": str(CHAT_V3T) if modal else CHAT_V3T_ENTRY, "force_chat_template": True,
               "kl_beta": 0.05, "drop_degenerate_groups": True, "use_chunked_grpo_logprobs": True,
               "learning_rate": 2.0e-05, "max_prompt_length": 8192, "max_completion_length": 1536,
               "use_peft": True, "lora_r": 16, "lora_alpha": 32, "lora_target_modules": QWEN_LORA,
               "seed": seed, "report_to": "none",
               "output_dir": out_dir or (f"/vol/runs/METHODS_GRPO_qwen3_8b_s{seed}" if modal else f"outputs/methods-grpo-qwen3-8b-s{seed}")}
        rm = ["use_liger_kernel"]
        notes.append("start: merge the SFT adapter first (scripts/after_training/merge_peft_adapters.py --adapter_dir <final checkpoint> "
                     "--output_dir <merged>); the fresh LoRA's disabled-adapter forward is then the SFT model, the KL anchor")
        notes.append("max_prompt_length 8192 holds every SFT prompt (make_sft drops rows over 8,192 tokens), so no prompt is left-truncated")
        return _load(base_p), upd, rm, base_p, notes
    if student == "grpo_lightning":
        base_p = BASES["grpo_lightning"]
        upd = {"model_name_or_path": sft_checkpoint or ("/vol/runs/METHODS_lightning_s20261215/checkpoint-FINAL" if modal
                                                        else "TODO-hf-user/assay-lab-methods-nemotron-sft"),
               "dataset": [dataset or ("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/data/grpo_lightning_extract.jsonl"
                                       if modal else "TODO-hf-user/assay-lab-methods-grpo-nemotron@train")],
               "kl_beta": 0.05, "drop_degenerate_groups": True, "learning_rate": 2.0e-06,
               "max_prompt_length": 8192, "max_completion_length": 1536, "seed": seed, "report_to": "none",
               "output_dir": out_dir or (f"/vol/runs/METHODS_GRPO_lightning_s{seed}" if modal else f"outputs/methods-grpo-lightning-s{seed}")}
        notes.append("full fine-tune as the recipe (the only offline GRPO shape measured on Lightning: 42.0 GiB peak on H200 at a "
                     "6,656-token window; this window is 9,728, unmeasured); kl_beta 0.05 scores the reference once at run start "
                     "(reference_logps.pt); lr 2e-6 is below the recipe's 5e-6 as a cautious start, unmeasured")
        notes.append("checkpoint-FINAL: replace with the SFT run's last checkpoint-N directory (the folded save)")
        return _load(base_p), upd, [], base_p, notes
    raise SystemExit(f"unknown student {student}")


def make(student, form, **kw):
    base, upd, rm, base_p, notes = build_cfg(student, form, **kw)
    cfg = copy.deepcopy(base)
    for k in rm:
        cfg.pop(k, None)
    cfg.update(upd)
    changed = sorted(k for k in set(cfg) | set(base) if cfg.get(k, "<absent>") != base.get(k, "<absent>"))
    stated = sorted(set(upd) | set(rm))
    assert set(changed) <= set(stated), f"{student}/{form}: keys changed beyond the stated set: {sorted(set(changed) - set(stated))}"
    if "max_steps" in cfg and cfg.get("save_strategy", "steps") == "steps":
        assert cfg["max_steps"] % cfg["save_steps"] == 0, (student, cfg["max_steps"], cfg["save_steps"])
    return cfg, {"student": student, "form": form, "base": str(base_p.relative_to(C.R)), "base_sha256": C.sha_file(base_p),
                 "keys_changed": changed, "keys_removed": [k for k in rm if k in base], "notes": notes}


def check_keys(cfg, keys):
    bad = sorted(k for k in cfg if k not in keys)
    assert not bad, f"keys Halo does not declare (it raises on these): {bad}"


def _env():
    """The environment transformers' apply_chat_template renders in (sandboxed, trim_blocks, lstrip_blocks, loopcontrols)."""
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    env.globals["strftime_now"] = lambda fmt: datetime.date(2026, 12, 8).strftime(fmt)   # a fixed date, so a render never drifts
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    return env


def load_template(path):
    """(template text, extra variables) from a .jinja file or a tokenizer_config.json (its chat_template, bos_token, eos_token)."""
    p = Path(path)
    if p.suffix == ".json":
        cfg = json.loads(p.read_text())
        tpl = cfg["chat_template"]
        if isinstance(tpl, list):
            tpl = next(t["template"] for t in tpl if t.get("name") == "default")
        tok = {k: (v["content"] if isinstance(v, dict) else v) for k, v in cfg.items() if k in ("bos_token", "eos_token") and v}
        return tpl, tok
    return p.read_text(), {}


def render(template_path, messages, add_generation_prompt=False, **kw):
    tpl, extra = load_template(template_path)
    return _env().from_string(tpl).render(messages=messages, add_generation_prompt=add_generation_prompt, **extra, **kw)


def completion_span(text, marker):
    assert text.count(marker) == 1, f"assistant marker occurs {text.count(marker)} times"
    return text.split(marker, 1)[1]


def check_render(row, template, marker):
    """The span after the marker is exactly what the row asks to be trained (think block + content + end of turn)."""
    msgs = row["messages"]
    text = render(template, msgs)
    span = completion_span(text, marker)
    last = msgs[-1]
    assert last["role"] == "assistant"
    if marker == MARK_V3T:
        want = last["content"] + "<|im_end|>\n"
    else:
        want = "<think>\n" + (last.get("reasoning_content") or "").strip("\n") + "\n</think>\n\n" + last["content"].lstrip("\n") + "<|im_end|>\n"
    assert span == want, f"completion span differs: {span[:120]!r} vs {want[:120]!r}"
    prompt = render(template, msgs[:-1], add_generation_prompt=True)
    assert text.startswith(prompt), "the generation-prompt rendering is not a prefix of the row"
    return len(span)


def check_template(template, marker, rows, **kw):
    """For a template this lane could not inspect (Lightning, Ministral: hub tokenizers, not cached here). Per row: the marker
    occurs exactly once, the span after it holds the assistant content verbatim, and the generation-prompt render is a prefix of
    the full render. Returns what surrounds the content in the span, for a person to read (think block before, end token after)."""
    seen = {}
    for r in rows:
        msgs = r["messages"]
        text = render(template, msgs, **kw)
        span = completion_span(text, marker)
        content = msgs[-1]["content"]
        assert content in span, "assistant content is not inside the completion span"
        assert text.startswith(render(template, msgs[:-1], add_generation_prompt=True, **kw)), "generation prompt is not a prefix"
        i = span.index(content)
        seen[(span[:i], span[i + len(content):])] = seen.get((span[:i], span[i + len(content):]), 0) + 1
    return [{"before_content": b, "after_content": a, "rows": n} for (b, a), n in sorted(seen.items(), key=lambda x: -x[1])]


def render_checks(extra_rows=None):
    out = {}
    fake = [{"messages": [{"role": "user", "content": "claim >>> X <<< paper"}, {"role": "assistant", "content": '{"a": 1}'}]},
            {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"},
                          {"role": "assistant", "content": '{"b": 2}', "reasoning_content": "step 1\nstep 2"}]}]
    replay = [json.loads(x) for x in C.V3T_REHEARSAL.read_text().splitlines()[:50]]
    for name, tpl, mark in (("v3t_chat", CHAT_V3T, MARK_V3T), ("qwen3_native", QWEN_NATIVE, MARK_QWEN)):
        rows = [r for r in fake if mark == MARK_QWEN or not r["messages"][-1].get("reasoning_content")] + replay + list(extra_rows or [])
        if mark == MARK_V3T:
            rows = [r for r in rows if not r["messages"][-1].get("reasoning_content")]
        out[name] = {"template": str(Path(tpl).relative_to(C.R)), "template_sha256": C.sha_file(tpl), "marker": mark,
                     "rows_checked": sum(1 for r in rows if check_render(r, tpl, mark) >= 0)}
    # one more equality the configs rely on: with no reasoning the two templates render the same text
    for r in replay[:20]:
        assert render(CHAT_V3T, r["messages"]) == render(QWEN_NATIVE, r["messages"]), "templates differ on a replay row"
    out["v3t_equals_native_without_reasoning"] = True
    return out


def steps_table():
    """Steps per record count and format, with V3T's replay rows (Qwen) and without (Ministral, Lightning first run)."""
    tab = []
    for n in (2000, 5000, 10000):
        for fmt in ("extract", "extract+bind"):
            m_rows = n * (2 if fmt == "extract+bind" else 1)
            m_tok = n * (ROW_TOKENS["extract"] + (ROW_TOKENS["bind"] if fmt == "extract+bind" else 0))
            for replay in (True, False):
                rows = m_rows + (REPLAY_ROWS if replay else 0)
                tok = m_tok + (REPLAY_ROW_TOKENS if replay else 0)
                tab.append({"records": n, "formats": fmt, "replay": replay, "rows": rows, "one_gpu_16_per_update": schedule(rows),
                            "lightning_8gpu_packed_est": packed_steps(tok)})
    return tab


def write_yaml(path, cfg, meta):
    head = [f"# Methods reader, {meta['student']} ({meta['form']} form). Written by assay_lab/methods_train/configs/mkconfigs.py; nothing launched.",
            f"# Base: {meta['base']} (sha256 {meta['base_sha256'][:16]}...); keys changed: {', '.join(meta['keys_changed'])}"
            + (f"; removed: {', '.join(meta['keys_removed'])}" if meta["keys_removed"] else "")]
    head += [f"# {n}" for n in meta["notes"]]
    Path(path).write_text("\n".join(head) + "\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=200))


STUDENTS = ("qwen3_8b", "qwen3_8b_reasoning", "lightning", "ministral3_8b", "grpo_qwen3_8b", "grpo_lightning")


def build(out_dir, student=None, mix_manifest=None, dataset=None, rows_file=None, sft_checkpoint=None):
    assert C.sha_file(V3T_MODAL) == V3T_MODAL_SHA, "V3T's Modal YAML changed"
    keys = halo_keys()
    rows = None
    if mix_manifest:
        man = json.loads(Path(mix_manifest).read_text())
        rows, dataset = man["rows"]["total"], dataset or man["out"]
    extra = [json.loads(x) for x in Path(rows_file).read_text().splitlines() if x] if rows_file else None
    rep = {"tool": "assay_lab/methods_train/configs/mkconfigs.py", "tool_sha256": C.sha_file(__file__), "seed": SEED,
           "halo_keys_known": len(keys), "configs": [], "render_checks": render_checks(extra), "steps_table": steps_table()}
    for st in ([student] if student else STUDENTS):
        for form in ("modal", "manifest"):
            cfg, meta = make(st, form, dataset=dataset if form == "modal" else None, rows=rows, sft_checkpoint=sft_checkpoint)
            check_keys(cfg, keys)
            p = Path(out_dir) / f"methods-{st.replace('_', '-')}.{form}.yaml"
            write_yaml(p, cfg, meta)
            assert yaml.safe_load(p.read_text()) == cfg
            meta.update(path=str(p.relative_to(C.R)) if p.is_relative_to(C.R) else str(p), sha256=C.sha_file(p))
            rep["configs"].append(meta)
    Path(out_dir, "CONFIGS_REPORT.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def selftest():
    keys = halo_keys()
    assert {"lora_target_modules", "assistant_message_template", "kl_beta", "drop_degenerate_groups", "max_steps"} <= keys
    try:
        check_keys({"lora_rank": 8}, keys)
        raise AssertionError("an undeclared key passed")
    except AssertionError as e:
        assert "does not declare" in str(e)
    assert schedule(13984, 4, 4) == {"rows": 13984, "updates_per_pass": 874, "save_steps": 437, "max_steps": 2622 * 2 // 3,
                                     "save_total_limit": 5, "passes_actual": 2.0}
    assert schedule(6993)["max_steps"] == 876 and schedule(3993)["max_steps"] == 500 and schedule(11993)["max_steps"] == 1500
    # qwen answer-only: only the keys V3T's run would change for these rows differ from V3T's YAML
    cfg, meta = make("qwen3_8b", "modal")
    assert set(meta["keys_changed"]) == {"dataset", "max_length", "per_device_train_batch_size", "gradient_accumulation_steps",
                                         "warmup_steps", "max_steps", "save_steps", "save_total_limit", "seed", "output_dir"}, meta
    assert cfg["assistant_message_template"] == MARK_V3T and cfg["chat_template"] == str(CHAT_V3T) and cfg["lora_r"] == 16
    cfg, meta = make("qwen3_8b_reasoning", "modal")
    assert cfg["assistant_message_template"] == MARK_QWEN and cfg["max_length"] == 10240
    cfg, meta = make("lightning", "modal")
    assert cfg["expert_parallel_size"] == 8 and cfg["merge_expert_lora_on_save"] and cfg["packing"] and "eval_steps" not in cfg
    cfg, meta = make("ministral3_8b", "modal")
    assert cfg["lora_target_modules"] == MINISTRAL_LORA and cfg["assistant_message_template"] == "[/INST]"
    cfg, meta = make("grpo_qwen3_8b", "modal")
    assert cfg["use_peft"] and cfg["kl_beta"] > 0 and "use_liger_kernel" not in cfg
    td = HERE / "_selftest_out"          # scratch inside the lane folder, removed after the check
    shutil.rmtree(td, ignore_errors=True)
    td.mkdir()
    try:
        rep = build(td)
        assert len(rep["configs"]) == 2 * len(STUDENTS)
        # planted: a reasoning row under V3T's template (which ignores reasoning_content) must fail, not train without its reasoning
        try:
            check_render({"messages": [{"role": "user", "content": "u"},
                                       {"role": "assistant", "content": "a", "reasoning_content": "r"}]}, CHAT_V3T, MARK_QWEN)
            raise AssertionError("reasoning row under the answer-only template passed")
        except AssertionError as e:
            assert "differs" in str(e) or "occurs" in str(e)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    replay = [json.loads(x) for x in C.V3T_REHEARSAL.read_text().splitlines()[:10]]
    spans = check_template(QWEN_NATIVE, MARK_QWEN, replay)
    assert spans == [{"before_content": "<think>\n\n</think>\n\n", "after_content": "<|im_end|>\n", "rows": 10}], spans
    tc = HERE / "_selftest_tokcfg.json"
    try:
        tc.write_text(json.dumps({"chat_template": "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST]{{ m.content }}[/INST]"
                                  "{% elif m.role == 'assistant' %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}",
                                  "bos_token": "<s>", "eos_token": {"content": "</s>"}}))
        sp = check_template(tc, "[/INST]", [{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}])
        assert sp == [{"before_content": "", "after_content": "</s>", "rows": 1}], sp
    finally:
        tc.unlink(missing_ok=True)
    out = {"selftest": "pass", "halo_keys_known": len(keys), "render_checks": rep["render_checks"],
           "check_template": {"qwen3_native_on_replay": spans, "tokenizer_config_json": "ok"}}
    Path(HERE, "SELFTEST_MKCONFIGS.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", default=str(HERE))
    b.add_argument("--student", choices=STUDENTS)
    b.add_argument("--mix-manifest")
    b.add_argument("--dataset")
    b.add_argument("--rows", help="a make_sft/mix jsonl to render-check (Qwen templates)")
    b.add_argument("--sft-checkpoint")
    t = sub.add_parser("check-template", help="render-check a downloaded tokenizer's template against a marker")
    t.add_argument("--template", required=True, help=".jinja file or tokenizer_config.json")
    t.add_argument("--marker", required=True, help="the YAML's assistant_message_template (use $'...' for newlines)")
    t.add_argument("--rows", required=True, help="training rows (jsonl with messages)")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "check-template":
        rows = [json.loads(x) for x in Path(a.rows).read_text().splitlines() if x]
        print(json.dumps({"template": a.template, "marker": a.marker, "rows": len(rows),
                          "spans": check_template(a.template, a.marker, rows)}, indent=1))
    elif a.cmd == "selftest":
        selftest()
    else:
        rep = build(a.out_dir, a.student, a.mix_manifest, a.dataset, a.rows, a.sft_checkpoint)
        print(json.dumps({c["path"]: c["keys_changed"] for c in rep["configs"]}, indent=1))


if __name__ == "__main__":
    main()
