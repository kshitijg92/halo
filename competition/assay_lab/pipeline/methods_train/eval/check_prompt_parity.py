"""Train/eval prompt parity: make_sft.py's prompts (common_mt.render_prompt) and the eval runner's (methods_runner.render_user,
vendored prompts) are byte-identical to the frozen p1 prompt files the baselines and the Methods test used. CPU, no labels, no
model outputs (p1 files hold prompts only). Run: python3 -I -B eval/check_prompt_parity.py   -> eval/PROMPT_PARITY.json"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import common_mt as C  # noqa: E402
import methods_runner as MR  # noqa: E402

SETS = (("test", C.GM / "inputs_methods.jsonl", C.GM / "prompts_methods_p1.jsonl"),
        ("dev", C.MD / "inputs_dev.jsonl", C.MD / "prompts_dev_base_p1.jsonl"),
        ("ext", C.MD / "inputs_ext.jsonl", C.MD / "prompts_ext_base_p1.jsonl"))


def main():
    res, bad = {}, 0
    for name, inp_p, pr_p in SETS:
        inps = {r["episode_id"]: r for r in C.read(inp_p)}
        cnt = {}
        for p in C.read(pr_p):
            fmt = p["task"].replace("scope_", "")
            want = p["messages"][0]["content"]
            for who, fn in (("make_sft", C.render_prompt), ("eval_runner", MR.render_user)):
                if who == "eval_runner" and fmt == "direct":
                    continue
                k = f"{who}_{fmt}"
                ok = fn(fmt, inps[p["episode_id"]]) == want
                cnt.setdefault(k, [0, 0])
                cnt[k][0] += ok
                cnt[k][1] += 1
                bad += not ok
        res[name] = {"inputs": str(inp_p.relative_to(C.R)), "inputs_sha256": C.sha_file(inp_p), "prompts": str(pr_p.relative_to(C.R)),
                     "prompts_sha256": C.sha_file(pr_p), "equal_of_total": cnt}
    res["all_equal"] = bad == 0
    (HERE / "PROMPT_PARITY.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"all_equal": res["all_equal"], "mismatches": bad}))
    assert bad == 0


if __name__ == "__main__":
    main()
