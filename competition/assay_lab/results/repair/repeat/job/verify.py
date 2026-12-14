"""Independent accounting for a complete paired general-check report, standard library only."""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
import re

CAPS = {"arc_off": 48, "mock_json": 128, "mock_native": 128, "bfcl": 512,
        "mmlu": 48, "gsm8k": 768, "arc_on": 8192}
MOCK = {"calls": 128, "direct": 32, **{f"form_{x}": 32 for x in range(4)}}
AST = ("simple", "multiple", "parallel", "parallel_multiple")
GROUPS = {"arc_off": {"all": 96}, "arc_on": {"all": 96, "prefix_128": 96, "prefix_512": 96,
                                              "prefix_2048": 96},
          "mock_json": MOCK, "mock_native": MOCK, "mmlu": {"all": 128}, "gsm8k": {"all": 96},
          "bfcl": {"ast": 96, "irrelevance": 48, **{x: 24 for x in AST}}}
CORE = set("n correct new_tokens at_cap absent closed unclosed malformed unclosed_at_cap unclosed_at_eos".split())


def require(cond, message):
    if not cond:
        raise ValueError(message)


def fields(task, group):
    if task.startswith("mock_"):
        return CORE | {"has_tag"} | (set() if group == "direct" else
                                     {"bare_json", "native", "fenced_json", "content_in_any_form"})
    if task == "bfcl":
        return CORE | {"has_tag", "bare_json", "checker_error"} | (
            {"plain_complete"} if group == "irrelevance" else set())
    return CORE | {"strict", "parsed", "legacy_correct", "credit_in_unclosed"}


def count(v):
    return type(v) is int and v >= 0


def duration(v):
    return type(v) in (int, float) and isfinite(v) and v >= 0


def verify(report, manifest_digest, adapter, config):
    require(report["complete"] is True and report["protocol"] == "qwen-general-v3d-1", "incomplete")
    require(set(report) == set("protocol complete manifest_sha256 model_revision adapter_sha256 "
                                "config_sha256 input_checks batch seed budget_seconds caps prefixes "
                                "arms paired versions load_seconds seconds".split()), "report fields")
    require(report["manifest_sha256"] == manifest_digest and report["adapter_sha256"] == adapter and
            report["config_sha256"] == config and all(re.fullmatch("[0-9a-f]{64}", v)
            for v in (config, adapter, manifest_digest)), "file pins")
    require(report["model_revision"] == "b968826d9c46dd6066d109eabc6255188de91218", "base revision")
    require(report["caps"] == CAPS and report["prefixes"] == [128, 512, 2048] and
            report["seed"] == 20261213 and report["batch"] == 32, "settings")
    require(duration(report["seconds"]) and duration(report["load_seconds"]) and
            60 <= report["budget_seconds"] <= 3300, "timing")
    require(set(report["arms"]) == {"base", "V3D"} and set(report["paired"]) ==
            set(report["input_checks"]) == set(CAPS), "stages")
    require(set(report["versions"]) == {"torch", "transformers", "peft", "device"} and
            all(isinstance(v, str) and len(v) < 100 for v in report["versions"].values()), "software")
    for task, sizes in GROUPS.items():
        evidence = report["input_checks"][task]
        require(set(evidence) == {"n", "max_prompt", "prompts_sha256", "token_ids_sha256"} and
                all(re.fullmatch("[0-9a-f]{64}", evidence[k]) for k in ("prompts_sha256", "token_ids_sha256"))
                and 1 <= evidence["max_prompt"] < 32768 - CAPS[task], "input integrity")
        require(evidence["n"] == {"bfcl": 144, "mock_json": 160, "mock_native": 160}.get(task, sizes.get("all")),
                "input denominators")
        for stages in report["arms"].values():
            require(set(stages) == set(CAPS) and set(stages[task]) == {"groups", "seconds"}
                    and duration(stages[task]["seconds"]), "arm")
            groups = stages[task]["groups"]
            require(set(groups) == set(sizes) == set(report["paired"][task]), "group names")
            for group, n in sizes.items():
                row = groups[group]
                cap = int(group.split("_")[1]) if group.startswith("prefix_") else CAPS[task]
                require(row["n"] == n and set(row) == fields(task, group), "metric panel")
                require(all(count(v) and v <= (n * cap if k == "new_tokens" else n)
                            for k, v in row.items()), "metric domain")
                require(row["unclosed_at_eos"] + row["unclosed_at_cap"] == row["unclosed"]
                        and row["unclosed_at_cap"] <= row["at_cap"]
                        and row["unclosed_at_eos"] <= n - row["at_cap"]
                        and row["new_tokens"] >= (n - row["at_cap"]) + cap * row["at_cap"], "termination")
                require(sum(row[k] for k in ("unclosed", "closed", "absent", "malformed")) == n, "think tags")
                if "strict" in row:
                    require(row["strict"] <= row["correct"] <= row["parsed"] <= n - row["unclosed"] -
                            row["malformed"] and row["credit_in_unclosed"] <= row["unclosed"] and
                            row["correct"] + row["credit_in_unclosed"] <= row["legacy_correct"]
                            <= row["correct"] + row["credit_in_unclosed"] + row["malformed"], "visible score")
                if "native" in row:
                    wanted = "native" if task == "mock_native" else "bare_json"
                    require(row["correct"] == row[wanted] and row["native"] + row["bare_json"] +
                            row["fenced_json"] == row["content_in_any_form"], "wrapper counts")
            if task == "arc_on":
                prev = None
                for k in ("prefix_128", "prefix_512", "prefix_2048", "all"):
                    if prev is not None:
                        require(groups[k]["new_tokens"] >= prev["new_tokens"] and
                                groups[k]["at_cap"] <= prev["at_cap"] and
                                groups[k]["unclosed_at_eos"] >= prev["unclosed_at_eos"], "prefix accounting")
                    prev = groups[k]
            if task == "bfcl" or task.startswith("mock_"):
                all_group, subgroups = ("ast", AST) if task == "bfcl" else ("calls", tuple(f"form_{i}" for i in range(4)))
                require(all(groups[all_group][k] == sum(groups[g][k] for g in subgroups)
                            for k in groups[all_group]), "subgroup coverage")
        for group, n in sizes.items():
            paired = report["paired"][task][group]
            require(set(paired) == fields(task, group) - {"n", "new_tokens"}, "paired fields")
            for key, cells in paired.items():
                require(set(cells) == {"n", "both", "base_only", "tuned_only", "neither", "delta_points"},
                        "pair format")
                yes, left, right, neither = (cells[k] for k in ("both", "base_only", "tuned_only", "neither"))
                require(all(count(v) for v in (yes, left, right, neither))
                        and n == cells["n"] == yes + left + right + neither, "four cells")
                require(yes + left == report["arms"]["base"][task]["groups"][group][key]
                        and yes + right == report["arms"]["V3D"][task]["groups"][group][key],
                        "paired margins")
                require(cells["delta_points"] == round(100 * (right - left) / n, 4), "paired difference")
        if task == "bfcl" or task.startswith("mock_"):
            key, parts = ("ast", AST) if task == "bfcl" else ("calls", tuple(f"form_{i}" for i in range(4)))
            paired = report["paired"][task]
            require(all(sum(paired[g][metric][cell] for g in parts) == cells[cell]
                        for metric, cells in paired[key].items()
                        for cell in ("both", "base_only", "tuned_only", "neither")), "paired subgroup sums")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--adapter-sha", required=True)
    ap.add_argument("--config-sha", required=True)
    args = ap.parse_args()
    x = json.loads(args.report.read_bytes())
    manifest = Path(__file__).resolve().with_name("manifest.json")
    verify(x, hashlib.sha256(manifest.read_bytes()).hexdigest(), args.adapter_sha, args.config_sha)
    for k in CAPS:
        for name, metrics in x["paired"][k].items():
            a = metrics["correct"]
            print(k, name, a["n"], "base", a["both"]+a["base_only"], "V3D", a["both"]+a["tuned_only"],
                  "base only", a["base_only"], "V3D only", a["tuned_only"])


if __name__ == "__main__":
    main()

