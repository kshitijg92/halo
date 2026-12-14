"""V2-SFT Modal launcher. Reuses lab.py (Stage 1 launcher) UNCHANGED: same Halo 1.3.0 image, same volume `assay-lab-dec04`, same file
placement (absolute local paths), same job_body (sequential commands, logs to /vol/logs/<label>.log, spend record /vol/spend/gpu_<label>_*.json).
This module only adds the V2-SFT files through lab.py's EXTRA_FILES hook (set before `import lab`) and defines its own app (name from
$APP, which must start with assay-lab-v2sft-). Writes on the volume: /vol/runs/v2sft_* (adapters, evals), /vol/logs/v2sft_*, /vol/spend/gpu_v2sft_*.
Entrypoints: preflight (CPU: token lengths of the training rows under chat.jinja, file hashes in the image) and job (one H100, a spec).
Usage: APP=assay-lab-v2sft-<x> modal run lab_v2sft.py::preflight | ::job --label <l> --spec <spec.json>"""
import json
import os
from pathlib import Path

import modal

LOCAL = modal.is_local()
ROOT = "/workspace/participant/halo-assay-investigator"
APP = os.environ.get("APP", "assay-lab-v2sft-container")   # inside the container the module is re-imported without $APP
if LOCAL:
    assert APP.startswith("assay-lab-v2sft-"), APP
V2 = "assay_lab/v2"
TRAINFIT = [f"v2tr_{i:03d}" for i in range(0, 200, 5)]
_pub_test = [json.loads(l)["case_id"] for l in open(f"{ROOT}/{V2}/pilot/test_public.jsonl")]
FILES_V2 = ([f"{V2}/code/{f}" for f in ("engine.py", "prompt.py", "cases.py")] +
            [f"{V2}/pilot/{s}_{k}.jsonl" for s in ("train", "test") for k in ("public", "hidden")] +
            [f"{V2}/pilot/tables/{c}.json" for c in _pub_test + TRAINFIT] +
            [f"{V2}/sft/data/v2sft_train.jsonl", "assay_lab/modal/eval_v2sft.py"] +
            [f"{V2}/sft/ext/test_{k}.jsonl" for k in ("public", "hidden")] +
            [f"{V2}/sft/ext/tables/{json.loads(l)['case_id']}.json" for l in open(f"{ROOT}/{V2}/sft/ext/test_public.jsonl")])
for f in FILES_V2:
    assert "final" not in f and (Path(ROOT) / f).is_file(), f
if LOCAL:
    os.environ["EXTRA_FILES"] = ",".join(FILES_V2)

import lab  # noqa: E402

app = modal.App(APP)
image = lab.image.add_local_python_source("lab")   # lab.py importable in the container (labv.py does the same)


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=5400, volumes={"/vol": lab.volume}, retries=0, scaledown_window=2)
def v2sft_job(label, spec):
    assert label.startswith("v2sft_"), label
    return lab.job_body(label, spec)


@app.function(image=image, cpu=2, memory=8192, timeout=900, volumes={"/vol": lab.volume.read_only()})
def preflight_fn():
    import hashlib
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/vol/qwen3-8b")
    chat = Path(f"{ROOT}/overnight_assay/chat.jinja").read_text()
    lens = []
    for l in open(f"{ROOT}/{V2}/sft/data/v2sft_train.jsonl"):
        m = json.loads(l)["messages"]
        ids = tok.apply_chat_template(m, chat_template=chat, tokenize=True, return_dict=False)
        lens.append(len(ids))
    test_first = []
    for l in open(f"{ROOT}/{V2}/pilot/test_public.jsonl"):
        p = json.loads(l)["prompt"]
        test_first.append(len(tok.apply_chat_template([{"role": "user", "content": p}], chat_template=chat, tokenize=True,
                                                      add_generation_prompt=True, return_dict=False)))
    sha = {f: hashlib.sha256((Path(ROOT) / f).read_bytes()).hexdigest() for f in
           [f"{V2}/sft/data/v2sft_train.jsonl", f"{V2}/code/engine.py", "assay_lab/modal/train_halo.py", "assay_lab/modal/eval_v2sft.py",
            "overnight_assay/chat.jinja", "overnight_assay/recipe.yaml"]}
    return {"n_rows": len(lens), "train_tokens_max": max(lens), "train_tokens_mean": sum(lens) / len(lens),
            "test_first_prompt_tokens_max": max(test_first), "sha256_in_image": sha}


@app.function(image=image, cpu=2, memory=8192, timeout=900, volumes={"/vol": lab.volume.read_only()})
def check_dump_fn(run_label):
    """Halo's collated examples (/vol/runs/<run_label>_meta/collator_dump.jsonl) vs the training rows rendered with chat.jinja and the
    pinned tokenizer: (1) input_ids equal some row's rendered ids exactly; (2) the unmasked labels are exactly, for every assistant turn
    of that row, the assistant header + target + <|im_end|> (variant H) or target + <|im_end|> (variant T), with label == input id."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/vol/qwen3-8b")
    chat = Path(f"{ROOT}/overnight_assay/chat.jinja").read_text()
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    HDR = enc("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    END = enc("<|im_end|>")
    index = {}
    for i, l in enumerate(open(f"{ROOT}/{V2}/sft/data/v2sft_train.jsonl")):
        m = json.loads(l)["messages"]
        ids = enc(tok.apply_chat_template(m, chat_template=chat, tokenize=False))
        # expected label positions: locate each assistant span by rendering prefixes
        spans_h, spans_t = [], []
        for k, msg in enumerate(m):
            if msg["role"] != "assistant":
                continue
            pre = enc(tok.apply_chat_template(m[:k], chat_template=chat, tokenize=False)) if k else []
            body = enc(msg["content"]) + END
            start_h = len(pre)
            spans_h.append((start_h, HDR + body))
            spans_t.append((start_h + len(HDR), body))
        index.setdefault(tuple(ids), (i, spans_h, spans_t))
    dump = [json.loads(l) for l in open(f"/vol/runs/{run_label}_meta/collator_dump.jsonl")]
    res = {"examples": len(dump), "input_ids_match_row": 0, "labels_all_assistant_turns_header_target_im_end": 0,
           "labels_all_assistant_turns_target_im_end": 0, "failures": []}
    for k, d in enumerate(dump):
        hit = index.get(tuple(d["input_ids"]))
        if not hit:
            res["failures"].append({"k": k, "why": "no row with identical input_ids", "len": len(d["input_ids"])}); continue
        res["input_ids_match_row"] += 1
        unm = {p: lab for p, lab in enumerate(d["labels"]) if lab != -100}
        ok_ids = all(d["input_ids"][p] == lab for p, lab in unm.items())
        def exp(spans):
            e = {}
            for st, toks in spans:
                for j, t in enumerate(toks):
                    e[st + j] = t
            return e
        if ok_ids and unm == exp(hit[1]):
            res["labels_all_assistant_turns_header_target_im_end"] += 1
        elif ok_ids and unm == exp(hit[2]):
            res["labels_all_assistant_turns_target_im_end"] += 1
        else:
            res["failures"].append({"k": k, "row": hit[0], "unmasked": len(unm), "expected_H": sum(len(t) for _, t in hit[1]),
                                    "unmasked_text": tok.decode(list(unm.values()))[:300]})
    return res


@app.local_entrypoint()
def checkdump(label: str):
    print("CHECK_DUMP", json.dumps(check_dump_fn.remote(label)), flush=True)


@app.local_entrypoint()
def preflight():
    print("PREFLIGHT", json.dumps(preflight_fn.remote()), flush=True)


@app.local_entrypoint()
def job(label: str, spec: str):
    rec = v2sft_job.remote(label, json.loads(Path(spec).read_text()))
    print("JOB_RESULT", json.dumps(rec), flush=True)
