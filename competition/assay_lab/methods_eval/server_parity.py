"""Server/offline prompt parity: do the token ids vLLM builds for a chat request equal the ids the offline runner built?

The one-time test ran methods_train/baseline/run_gen_student.py, which renders each prompt with the model's own chat template
(apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)), then tokenizes the text with
add_special_tokens=False. This check calls the VENDORED copy of that code (run_gen_student.render_prompts, byte-identical) on a
local tokenizer, asks the live server's /tokenize endpoint for the same messages, and compares the id lists.
Records: N attempt-1 prompts spread evenly over data/prompts_open.jsonl, plus two retry-shaped prompts built with the vendored
build_prompts retry texts (user, assistant, user): one with an EMPTY assistant turn (RETRY_EMPTY, as after a length stop) and one
with a non-empty unreadable reply (RETRY).
Also reported: the tokenizer's all_special_tokens vs the client's strip list (methods_eval/client.py SPECIAL_TOKENS), the template
kwargs the offline runner would pass, and whether every rendered prompt opens a <think> block.
Needs `transformers` (and the tokenizer files: a local path or a Hub id the machine can fetch). Coordinator-run, during the parity
run; nothing else in the package needs transformers.
Usage: python -I -B server_parity.py --server-url $VLLM_SERVER_URL --model <served name> [--tokenizer PATH_OR_ID]
                                     [--data DIR] [--n 20] [--report FILE] [--trust-remote-code]
stdout: one JSON line {n_records, n_equal, mismatched_ids, special_tokens_match, template_kwargs, prompts_opening_think, ...};
exit 0 iff every record matches. The report file (default ./server_parity_report.json) shows the token window around the first
difference of each mismatch (paper text: keep local)."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods_eval import client as CL  # noqa: E402
from methods_eval import core, shim  # noqa: E402

UNREADABLE_REPLY = '{"exposure_hours": {"value": 72, "quote": "for 72 h"}}'   # a reply missing six fields (schema failure)


def records(prompts, n, BP):
    """N attempt-1 records spread over prompts, plus the two retry shapes on the first record."""
    n = max(1, min(n, len(prompts)))
    idx = sorted({round(i * (len(prompts) - 1) / max(1, n - 1)) for i in range(n)})
    recs = [{"id": f"p1|{prompts[i]['claim_id']}", "messages": prompts[i]["messages"]} for i in idx]
    first = prompts[idx[0]]["messages"]
    recs.append({"id": f"retry_empty|{prompts[idx[0]]['claim_id']}",
                 "messages": first + [{"role": "assistant", "content": ""}, {"role": "user", "content": BP.RETRY_EMPTY}]})
    msg = "a required field was missing or had a value outside the allowed list: exposure_mode, readout, assay_format, " \
          "cell_modification, data_origin, treatment"
    recs.append({"id": f"retry_schema|{prompts[idx[0]]['claim_id']}",
                 "messages": first + [{"role": "assistant", "content": UNREADABLE_REPLY},
                                      {"role": "user", "content": BP.RETRY.format(msg=msg)}]})
    return recs


def local_ids(tok, recs, RG):
    """The offline runner's own code path (vendored run_gen_student.render_prompts, thinking on, no system message)."""
    ids, kw, opens = RG.render_prompts(tok, recs, "on", None)
    return ids, kw, opens


def server_ids(base, model, messages, headers=None):
    b = {"model": model, "messages": messages, "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": True},
         "add_special_tokens": False}
    return CL.post_json(base + "/tokenize", b, 300, retries=2, headers=headers)["tokens"]


def compare(recs, loc, srv, decode=None, window=12):
    rows = []
    for r, a, b in zip(recs, loc, srv):
        same = list(a) == list(b)
        row = {"id": r["id"], "equal": same, "local_len": len(a), "server_len": len(b)}
        if not same:
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            row["first_diff"] = k
            row["local_ids"], row["server_ids"] = list(a[max(0, k - window):k + window]), list(b[max(0, k - window):k + window])
            if decode:
                row["local_text"], row["server_text"] = decode(row["local_ids"]), decode(row["server_ids"])
        rows.append(row)
    return rows


def run(tok, base, model, prompts, n, M, headers=None):
    recs = records(prompts, n, M.BP)
    loc, kw, opens = local_ids(tok, recs, M.RG)
    srv = [server_ids(base, model, r["messages"], headers) for r in recs]
    dec = (lambda ids: tok.decode(ids, skip_special_tokens=False)) if hasattr(tok, "decode") else None
    rows = compare(recs, loc, srv, dec)
    special = list(getattr(tok, "all_special_tokens", []))
    summ = {"n_records": len(rows), "n_equal": sum(r["equal"] for r in rows),
            "mismatched_ids": [r["id"] for r in rows if not r["equal"]],
            "special_tokens": special, "special_tokens_match": sorted(special) == sorted(CL.SPECIAL_TOKENS),
            "template_kwargs": kw, "prompts_opening_think": sum(opens), "server": base, "model": model}
    return summ, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", help="local path or Hub id of the tokenizer (default: --model)")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--report", default="server_parity_report.json")
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args(argv)
    M = shim.load()
    from transformers import AutoTokenizer  # noqa: PLC0415  (only this script needs transformers)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model, trust_remote_code=a.trust_remote_code)
    prompts = core.read_jsonl(Path(a.data) / "prompts_open.jsonl")
    key = os.environ.get("VLLM_API_KEY")
    summ, rows = run(tok, CL.base_url(a.server_url), a.model, prompts, a.n, M, {"Authorization": f"Bearer {key}"} if key else None)
    Path(a.report).write_text(json.dumps({"summary": summ, "records": rows}, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ))
    return 0 if summ["n_equal"] == summ["n_records"] else 1


if __name__ == "__main__":
    sys.exit(main())
