"""Exact token lengths of the V3 SFT rows under Halo's recipe (W8, gate G6 length part).

Tokenizer: day1_tests/assay_v2/hf/qwen3-8b/tokenizer.json (sha256 checked; compared with the hashes the JM/repair Modal source dumps
recorded for /vol/qwen3-8b, assay_lab/modal/logs/{jm,rep}_src.log, and check_dump.py's pin).
Halo's row tokenisation, reproduced from halo/data/chat_render.py + pipeline/text_rows.py + completion_spans.py (Halo 1.3.0 source in
submission/halo; its package needs transformers 5.x and datasets, so it is not imported here):
  text = tokenizer.apply_chat_template(row["messages"], tokenize=False)  with chat_template = overnight_assay/chat.jinja (force_chat_template)
  ids  = tokenizer(text, add_special_tokens=False)                    (tokenize_rendered: Qwen3 adds no specials, tokenizer("") == [])
  no terminator is appended (close_final_assistant_turn: the render ends '<|im_end|>\\n', ends_with_terminator ignores trailing whitespace)
  row dropped iff len(ids) > max_length (build_chat_row_processor) -> counted here as rows_over_3072 (must be 0; nothing is filtered here)
  labels: every occurrence of the marker tok('<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n') starts a span that ends at the first
          eos (<|im_end|>; resolve_eos_token_ids drops the pad <|endoftext|>) before the next marker, marker included (PADDED_SPAN_POLICY).
Validation on JM's own rows: all 32 examples of Halo's in-container collator dump (results/runs/JM_s20261202_meta/collator_dump.jsonl:
input_ids without padding, labels) must equal a JM row's ids exactly, with identical labels; JM growth max/mean vs GENERATION.md (659 / 549.1).
Also: the string-level chat.jinja port in envs/_common.py equals the HF jinja render on every row.
Run: ~/agentenv-posttraining-lab/.venv/bin/python -I -B tokens.py [--rows-dir rows] -> train/TOKENS.json"""
import sys
sys.dont_write_bytecode = True
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/envs")
sys.path.insert(0, V3 + "/train")
import _common as C  # noqa: E402

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import schedule_v3 as S  # noqa: E402

TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
TOKCFG_SHA = "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
JMG = C.LAB / "eval/jm/jm_growth.jsonl"
JMCP = C.LAB / "cellpainting/sft/executor_variant/sft_singleturn.jsonl"
DUMP = C.LAB / "modal/results/runs/JM_s20261202_meta/collator_dump.jsonl"
MAXLEN = 3072
# DESIGN_V3 2.1: tokens per pass per family (rows x tokens/row), total ~20M, accepted band +-15%
DESIGN = {"growth": 3.6e6, "cp": 3.4e6, "v2": 8.6e6, "kill": 4.8e6}
DESIGN_ROWS = {"growth": 5760, "cp": 3360, "v2": 4800, "kill": 2400}
JM_FLOOR = {"growth": 3168, "cp": 2160}   # row-passes JM's checkpoint saw (DESIGN 2.0 principle 3; CP = 1,080 rows x 2 epochs)


def recorded_tokenizer_hashes(lab=None):  # PORTABLE (jm): called only by train/jm_check.py (optional)
    lab = Path(lab) if lab else C.LAB
    out = {}
    for name in ("jm_src.log", "rep_src.log"):
        p = lab / "modal/logs" / name
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("sha:tokenizer"):
                k, v = line.split(" ", 1)
                out.setdefault(k[4:], {})[name] = v.strip()
    src = (lab / "modal/check_dump.py").read_text()
    out.setdefault("tokenizer.json", {})["check_dump.py (prefix pin)"] = "aeb13307" if 'startswith("aeb13307")' in src else None
    return out


class Halo:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(C.TOKDIR))
        self.chat = C.CHAT_JINJA.read_text()
        assert self.tok("", add_special_tokens=True)["input_ids"] == [], "tokenizer adds specials: Halo would pass add_special_tokens=True"
        self.marker = self.tok(C.GEN_PROMPT, add_special_tokens=False)["input_ids"]
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>")}
        assert self.tok.eos_token == "<|im_end|>"

    def render(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, chat_template=self.chat)

    def encode(self, msgs):
        text = self.render(msgs)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return text, ids

    def labels(self, ids):
        m = len(self.marker)
        starts = [i for i in range(len(ids)) if ids[i:i + m] == self.marker]
        lab = [-100] * len(ids)
        bounds = starts[1:] + [len(ids)]
        spans = []
        for s, up in zip(starts, bounds):
            e = next((k for k in range(s, up) if ids[k] in self.eos), -1)
            if e == -1:
                continue
            for k in range(s, e + 1):
                lab[k] = ids[k]
            spans.append((s, e))
        return lab, spans


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.floor(q * (len(xs) - 1) + 0.5)))] if xs else None


def stats(lens):
    return {"n": len(lens), "total": sum(lens), "mean": round(sum(lens) / len(lens), 1) if lens else None, "p50": pct(lens, 0.5),
            "p95": pct(lens, 0.95), "max": max(lens) if lens else None, "min": min(lens) if lens else None}


def measure_rows(H, rows, ids_of=None):
    full, trained, over, port_bad, spans_bad = [], [], [], 0, 0
    for i, r in enumerate(rows):
        msgs = r["messages"]
        text, ids = H.encode(msgs)
        port_bad += C.chat_jinja_render(msgs) != text
        lab, spans = H.labels(ids)
        n_asst = sum(m["role"] == "assistant" for m in msgs)
        spans_bad += len(spans) != n_asst
        full.append(len(ids))
        trained.append(sum(x != -100 for x in lab))
        if len(ids) > MAXLEN:
            over.append(i)
        if ids_of is not None:
            ids_of.append((ids, lab))
    return full, trained, over, port_bad, spans_bad


def validate_jm(H, jmg=JMG, jmcp=JMCP, dump=DUMP):  # PORTABLE (jm): called only by train/jm_check.py (optional)
    rows = C.load_jsonl(jmg) + C.load_jsonl(jmcp)
    enc = []
    full, trained, over, port_bad, spans_bad = measure_rows(H, rows, enc)
    index = {}
    for i, (ids, lab) in enumerate(enc):
        index.setdefault(tuple(ids), (i, lab))
    dump = C.load_jsonl(dump)
    match_ids = match_labels = 0
    fails = []
    for k, d in enumerate(dump):
        hit = index.get(tuple(d["input_ids"]))
        if not hit:
            fails.append({"k": k, "why": "no JM row with identical input_ids", "len": len(d["input_ids"])})
            continue
        match_ids += 1
        if hit[1] == d["labels"]:
            match_labels += 1
        else:
            fails.append({"k": k, "why": "labels differ", "row": hit[0]})
    g = full[:1584]
    return {"jm_rows": len(rows), "collator_dump_examples": len(dump), "dump_input_ids_equal_a_row": match_ids,
            "dump_labels_equal_computed_labels": match_labels, "failures": fails[:5],
            "jm_growth_tokens": stats(g), "jm_cp_tokens": stats(full[1584:]),
            "generation_md_reference": {"jm_growth_max": 659, "jm_growth_mean": 549.1},
            "jm_growth_matches_reference": max(g) == 659 and abs(sum(g) / len(g) - 549.1) < 0.05,
            "rows_over_3072": len(over), "chat_jinja_port_mismatch": port_bad, "rows_with_spans_ne_assistant_turns": spans_bad,
            "jm_total_tokens_per_epoch": sum(full), "jm_updates": 2 * S.updates_per_pass(len(rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", default=str(Path(V3) / "train/rows"))
    ap.add_argument("--tag", default="train")
    ap.add_argument("--out", default=str(Path(V3) / "train/TOKENS.json"))
    ap.add_argument("--skip-alt", action="store_true", help="skip the v2/kill per-decision (Qwen3-template) alternative")
    a = ap.parse_args()
    t0 = time.time()
    started = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    tok_sha, cfg_sha = C.file_sha(C.TOKDIR / "tokenizer.json"), C.file_sha(C.TOKDIR / "tokenizer_config.json")
    rec = {}  # PORTABLE (jm): the JM-era Modal logs are read only by train/jm_check.py (optional)
    tokinfo = {"path": str(C.TOKDIR / "tokenizer.json"), "sha256": tok_sha, "tokenizer_config_sha256": cfg_sha, "recorded_in_repo": rec,
               "matches_recorded": tok_sha == TOK_SHA and all(v == tok_sha for v in rec.get("tokenizer.json", {}).values() if len(v) == 64)
               and all(v == cfg_sha for v in rec.get("tokenizer_config.json", {}).values())}
    assert tok_sha == TOK_SHA and cfg_sha == TOKCFG_SHA
    H = Halo()
    import transformers
    res = {"tool": "assay_lab/v3/train/tokens.py", "tool_sha256": C.file_sha(__file__), "started": started, "tokenizer": tokinfo,
           "transformers_local": transformers.__version__, "chat_jinja_sha256": C.file_sha(C.CHAT_JINJA), "max_length": MAXLEN,
           "method": "Halo 1.3.0 row tokenisation reproduced (see docstring); validated on JM rows against Halo's in-container collator dump"}
    res["jm_validation"] = "split out (PORTABLE): optional train/jm_check.py validates on the JM-era rows and collator dump"
    fams = {}
    for fam in ("growth", "cp", "v2", "kill"):
        p = Path(a.rows_dir) / f"{fam}_{a.tag}.jsonl"
        if not p.exists():
            continue
        rows = C.load_jsonl(p)
        metas = C.load_jsonl(str(p) + ".meta.jsonl")
        full, trained, over, port_bad, spans_bad = measure_rows(H, rows)
        prompt = [f - t for f, t in zip(full, trained)]
        decisions = sum(len(m["turns_in_row"]) for m in metas)
        fams[fam] = {"rows_file": str(p.relative_to(C.ROOT)), "rows_sha256": C.file_sha(p), "rows": len(rows), "decisions_trained": decisions,
                     "row_tokens": stats(full), "trained_tokens": stats(trained), "prompt_tokens": stats(prompt),
                     "rows_over_3072": len(over), "rows_over_3072_episode_ids": [metas[i]["episode_id"] for i in over],
                     "rows_over_3000": sum(x > 3000 for x in full),
                     "rows_over_3000_episode_ids": sorted({metas[i]["episode_id"] for i, x in enumerate(full) if x > 3000}),
                     "rows_over_2800": sum(x > 2800 for x in full), "chat_jinja_port_mismatch": port_bad,
                     "rows_with_spans_ne_assistant_turns": spans_bad,
                     "design_2_1": {"tokens_per_pass_target": DESIGN[fam], "rows_target": DESIGN_ROWS[fam],
                                    "ratio_tokens_vs_target": round(sum(full) / DESIGN[fam], 3),
                                    "within_15pct": abs(sum(full) / DESIGN[fam] - 1) <= 0.15}}
        print(fam, json.dumps({k: fams[fam][k] for k in ("rows", "row_tokens", "rows_over_3072", "rows_over_3000")}), flush=True)
    if not a.skip_alt:
        for fam in ("v2", "kill"):
            if fam not in fams:
                continue
            A = importlib.import_module(f"{fam}_adapter")
            eps = C.load_jsonl(Path(V3) / fam / f"{a.tag}.jsonl")
            rows, seen, dup = [], set(), 0
            for ep in eps:
                for _, row, _m in A.sft_rows(ep, "perdecision_qwen3"):
                    key = C.row_key(row["messages"])
                    if key in seen:
                        dup += 1
                        continue
                    seen.add(key)
                    rows.append(row)
            full, trained, over, _, spans_bad = measure_rows(H, rows)
            fams[fam]["alternative_perdecision_qwen3"] = {
                "note": "CP-style single-turn rows (history without think blocks); valid only if the v2/kill eval uses the Qwen3 template "
                        "(enable_thinking=False) instead of eval_v2sft's chat.jinja",
                "rows": len(rows), "duplicates_dropped": dup, "row_tokens": stats(full), "rows_over_3072": len(over),
                "rows_with_spans_ne_1": spans_bad, "ratio_tokens_vs_design": round(sum(full) / DESIGN[fam], 3)}
            print(fam, "alt", json.dumps(fams[fam]["alternative_perdecision_qwen3"]["row_tokens"]), flush=True)
    res["families"] = fams
    n_rows = sum(f["rows"] for f in fams.values())
    tot = sum(f["row_tokens"]["total"] for f in fams.values())
    ppass = S.updates_per_pass(n_rows)
    plan = S.plan(n_rows)
    res["provisional_plan"] = {
        "note": "rows as rendered (de-duplicated), one copy of every row per pass (no upsampling)",
        "inputs": {k: v["rows_file"] for k, v in fams.items()},
        "rows_per_pass": n_rows, "row_tokens_per_pass": tot, "prompt_tokens_per_pass": sum(f["prompt_tokens"]["total"] for f in fams.values()),
        "design_2_1_total": 20e6, "ratio_vs_design_total": round(tot / 20e6, 3),
        "per_family_tokens_share": {k: round(v["row_tokens"]["total"] / tot, 3) for k, v in fams.items()},
        "per_family_within_15pct_of_design": {k: v["design_2_1"]["within_15pct"] for k, v in fams.items()},
        "updates_per_pass": ppass, "schedule": plan,
        "exposure_vs_jm_floor": {k: {"rows_per_pass": fams[k]["rows"], "jm_floor_row_passes": JM_FLOOR[k],
                                     "passes_to_floor": round(JM_FLOOR[k] / fams[k]["rows"], 3)} for k in JM_FLOOR if k in fams}}
    res["all_rows_over_3072"] = sum(f["rows_over_3072"] for f in fams.values())
    res["all_rows_over_3000"] = sum(f["rows_over_3000"] for f in fams.values())
    res["finished"] = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    res["runtime_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("over_3072", res["all_rows_over_3072"], "over_3000", res["all_rows_over_3000"], "plan", json.dumps(res["provisional_plan"]["schedule"]), flush=True)


if __name__ == "__main__":
    main()
