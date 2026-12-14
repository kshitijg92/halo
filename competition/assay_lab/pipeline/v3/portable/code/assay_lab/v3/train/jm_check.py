"""PORTABLE (not in the pinned V3 tree): the JM-era validation of train/tokens.py, split out of the main chain as an optional check.

It does not feed v3_sft.jsonl. It checks that the Halo row tokenisation reproduced in tokens.py (Halo class) matches Halo's own
in-container collator on JM's rows: all 32 collator-dump examples must equal a JM row's input_ids with identical labels, JM growth
max/mean must match GENERATION.md (659 / 549.1), and the tokenizer hashes recorded by the JM/repair Modal source dumps and
check_dump.py's prefix pin must equal the tokenizer used here. Reference values are those of the Dec 5 timed rerun (tokens.log).

JM-era inputs (not in the inputs bundle; relative to --jm-root, default the rebuild root):
  assay_lab/eval/jm/jm_growth.jsonl
  assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl
  assay_lab/modal/results/runs/JM_s20261202_meta/collator_dump.jsonl
  assay_lab/modal/logs/jm_src.log, assay_lab/modal/logs/rep_src.log, assay_lab/modal/check_dump.py
Usage: python -I -B train/jm_check.py [--jm-root DIR] [--out train/JM_CHECK.json]   exit 0 = pass, 1 = fail"""
import sys
sys.dont_write_bytecode = True
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/envs")
sys.path.insert(0, V3 + "/train")
import _common as C  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import tokens as T  # noqa: E402

REFERENCE = {"jm_rows": 2664, "collator_dump_examples": 32, "dump_input_ids_equal_a_row": 32, "dump_labels_equal_computed_labels": 32,
             "jm_growth_matches_reference": True, "rows_over_3072": 0, "chat_jinja_port_mismatch": 0,
             "rows_with_spans_ne_assistant_turns": 0, "jm_total_tokens_per_epoch": 2968492, "jm_updates": 334}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jm-root", default=str(C.ROOT))
    ap.add_argument("--out", default=str(Path(V3) / "train/JM_CHECK.json"))
    a = ap.parse_args()
    lab = Path(a.jm_root) / "assay_lab"
    tok_sha, cfg_sha = C.file_sha(C.TOKDIR / "tokenizer.json"), C.file_sha(C.TOKDIR / "tokenizer_config.json")
    rec = T.recorded_tokenizer_hashes(lab=lab)
    matches = tok_sha == T.TOK_SHA and all(v == tok_sha for v in rec.get("tokenizer.json", {}).values() if len(v) == 64) \
        and all(v == cfg_sha for v in rec.get("tokenizer_config.json", {}).values()) \
        and rec.get("tokenizer.json", {}).get("check_dump.py (prefix pin)") == tok_sha[:8]
    H = T.Halo()
    v = T.validate_jm(H, jmg=lab / "eval/jm/jm_growth.jsonl", jmcp=lab / "cellpainting/sft/executor_variant/sft_singleturn.jsonl",
                      dump=lab / "modal/results/runs/JM_s20261202_meta/collator_dump.jsonl")
    bad = {k: (v.get(k), want) for k, want in REFERENCE.items() if v.get(k) != want}
    res = {"tool": "assay_lab/v3/train/jm_check.py", "tokenizer_sha256": tok_sha, "tokenizer_config_sha256": cfg_sha,
           "recorded_in_repo": rec, "matches_recorded": matches, "jm_validation": v, "reference": REFERENCE, "mismatches": bad,
           "pass": matches and not bad}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("JM check", json.dumps({k: x for k, x in v.items() if k != "failures"}), "matches_recorded", matches, "pass", res["pass"], flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
