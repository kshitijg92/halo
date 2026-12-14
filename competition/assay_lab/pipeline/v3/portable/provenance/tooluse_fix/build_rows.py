"""V3T step 5 (local CPU, agentenv venv): render the selected rehearsal items as Halo SFT rows in V3's row format, proving per row that the
training tokens equal the eval prompt tokens + base's generated tokens + <|im_end|> (v3t_common.roundtrip; asserted for EVERY row).

Row format (as V3's rows): one JSON object per line with only "messages" (json.dumps(..., ensure_ascii=False), the serialisation most V3
rows use); metadata in a line-aligned sidecar <rows>.meta.jsonl. Messages: [system = the native Qwen3 tools block sliced from the native
render, user = the query, assistant = base Qwen3-8B's raw greedy output]. Under V3's unchanged recipe (overnight_assay/chat.jinja,
force_chat_template, train_on_completions_only, assistant_message_template '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n') the row
renders byte-identically to the TOOLUSE eval prompt (regress/tooluse/gen_tooluse.py's native render with tools, enable_thinking=False)
followed by the target and '<|im_end|>\\n'; loss falls on the marker, the target and <|im_end|> only, exactly as on V3's own rows.
Writes rows/tooluse_rehearsal.jsonl, rows/tooluse_rehearsal.jsonl.meta.jsonl, rows/ROWS_MANIFEST.json.
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B build_rows.py [--kept rows/kept_items.jsonl]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3t_common as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept", default=str(HERE / "rows/kept_items.jsonl"))
    ap.add_argument("--out", default=str(HERE / "rows/tooluse_rehearsal.jsonl"))
    a = ap.parse_args()
    import transformers
    H = V.halo()
    kept = [json.loads(x) for x in Path(a.kept).read_text().splitlines() if x.strip()]
    lines, metas, stats = [], [], []
    for it in kept:
        msgs, rep = V.roundtrip(H, it, it["target"])
        assert rep["ok"], (it["id"], rep)
        lines.append(json.dumps({"messages": msgs}, ensure_ascii=False))
        metas.append({"row": len(metas), "family": "tooluse", "item_id": it["id"], "category": it["category"], "split": "train",
                      "schema_style": it["schema_style"], "python_hint": it["python_hint"], "n_functions": len(it["functions"]),
                      "n_intended_calls": len(it["intended"]), "target_has_tool_call": "<tool_call>" in it["target"]["raw"],
                      "domain": it["gen"]["domain"], "gen_req_id": it["gen"]["req_id"], "prompt_sha256": it["target"]["prompt_sha256"],
                      "row_tokens": rep["row_tokens"], "trained_tokens": rep["trained_tokens"], "row_key": V.sha_text("\x1e".join(
                          m["role"] + "\x1f" + m["content"] for m in msgs))})
        stats.append(rep)
    assert len({m["row_key"] for m in metas}) == len(metas), "duplicate rehearsal rows"
    out = Path(a.out)
    out.write_text("".join(x + "\n" for x in lines))
    Path(str(out) + ".meta.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metas))
    full = [s["row_tokens"] for s in stats]
    trn = [s["trained_tokens"] for s in stats]
    man = {"tool": "assay_lab/v3/tooluse_fix/build_rows.py", "tool_sha256": V.sha_file(__file__),
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "transformers_local": transformers.__version__,
           "tokenizer_sha256": V.TOK_SHA, "chat_jinja_sha256": V.sha_file(V.CHAT_JINJA),
           "kept": str(Path(a.kept).resolve().relative_to(V.ROOT)), "kept_sha256": V.sha_file(a.kept),
           "rows": len(lines), "by_category": dict(Counter(m["category"] for m in metas)),
           "roundtrip_proved_rows": sum(s["ok"] for s in stats),
           "row_tokens": {"total": sum(full), "mean": round(sum(full) / len(full), 1), "max": max(full), "min": min(full)},
           "trained_tokens": {"total": sum(trn), "mean": round(sum(trn) / len(trn), 1), "max": max(trn)},
           "rows_over_3072": sum(x > 3072 for x in full),
           "output": str(out.resolve().relative_to(V.ROOT)), "output_sha256": V.sha_file(out),
           "meta_sha256": V.sha_file(str(out) + ".meta.jsonl")}
    (out.parent / "ROWS_MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
