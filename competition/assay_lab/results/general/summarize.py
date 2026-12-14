"""Aggregate arithmetic. Verify a paired V3C report before rendering descriptive aggregate tables."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "job"))
from verify import verify

PROBE_PIN = "296982f96eda13eed9013504adcc39a50c27caccf50b01e74a129b10da334d02"


def signed(i):
    return str(i) if i == 0 else f"{i:+d}"


def delta(d):
    return d["tuned_only"] - d["base_only"]


def summary(report, weights_sha, config_sha, manifest=PROBE_PIN):
    verify(report, manifest, weights_sha, config_sha)
    bits = report["paired"]
    output = [
        "# Can the model still deliver an answer?",
        "",
        "One paired diagnostic on the same questions and tool requests. These topic-filtered public subsets and synthetic requests cannot predict Halo’s hidden checks.",
        "",
        "| Test | n | Base | V3C | V3C only | Base only | Both | Neither | Change, pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def row(name, task, group, field="correct"):
        c = bits[task][group][field]
        y, w, l, n = c["both"], c["tuned_only"], c["base_only"], c["n"]
        output.append(f"| {name} | {n} | {y+l} | {y+w} | {w} | {l} | {y} | {c['neither']} | {c['delta_points']:+.2f} |")

    row("ARC on, visible", "arc_on", "all")
    row("ARC off, visible", "arc_off", "all")
    row("MMLU, eight subjects", "mmlu", "all")
    row("GSM8K, flexible number", "gsm8k", "all")
    row("GSM8K, boxed number", "gsm8k", "all", "strict")
    row("BFCL, AST", "bfcl", "ast")
    row("BFCL, irrelevance", "bfcl", "irrelevance")
    row("BFCL, complete plain reply", "bfcl", "irrelevance", "plain_complete")
    for task, label in [("mock_json", "Bare JSON"), ("mock_native", "Native tag")]:
        row(label + ", exact call", task, "calls")
        row(label + ", word control", task, "direct")
    output.extend(["", "## What was visible at each ARC budget?", "",
                   "Each shorter budget uses the same long sampled replies cut at the stated token. A stop token counts as an ending. An unclosed thinking block receives zero visible credit. The permissive diagnostic can read text inside that block.", "",
                   "| Arm | Tokens allowed | Visible | Whole letter | Permissive | Unclosed, EOS | Unclosed, cap | Hit cap | Credit inside unfinished text |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, arm in report["arms"].items():
        for g in ("prefix_128", "prefix_512", "prefix_2048", "all"):
            cap = 8192 if g == "all" else int(g.split("_")[1])
            r = arm["arc_on"]["groups"][g]
            output.append(f"| {name} | {cap:,} | {r['correct']} | {r['strict']} | {r['legacy_correct']} | {r['unclosed_at_eos']} | {r['unclosed_at_cap']} | {r['at_cap']} | {r['credit_in_unclosed']} |")
    cells = bits["arc_on"]["all"]
    gap = delta(cells["correct"])
    old_gap = delta(cells["legacy_correct"])
    unfinished = delta(cells["credit_in_unclosed"])
    malformed = old_gap - gap - unfinished
    output.extend(["", f"Across 96 sampled replies per arm, visible successes changed by **{signed(gap)}**. "
                   f"The permissive count changed by {signed(old_gap)}. Credit withheld from unfinished replies changed by {signed(unfinished)}, "
                   f"and credit withheld for other malformed tags changed by {signed(malformed)}. These are accounting differences. They do not identify a causal mechanism or a change in knowledge.",
                   "", "## Which calls supplied the right arguments?", "",
                   "| Arm | Expected interface | Bare JSON | Native tags | Fenced JSON | Other or wrong | Hit cap |",
                   "|---|---|---:|---:|---:|---:|---:|"])
    for name, arm in report["arms"].items():
        for task in ("mock_json", "mock_native"):
            r = arm[task]["groups"]["calls"]
            label = "Bare JSON" if task == "mock_json" else "Native tags"
            output.append(f"| {name} | {label} | {r['bare_json']} | {r['native']} | {r['fenced_json']} | {r['n'] - r['content_in_any_form']} | {r['at_cap']} |")
    output.extend(["", "Each of the four repeated mock forms contributes 32 calls. The primary score credits only the requested wrapper and exact typed arguments. No service ran. A correctly wrapped response can still lack a final stop token at the budget.",
                   "", "## Interpretation limits", "",
                   "The ARC modes change sampling and length along with thinking. BFCL reuses part of the project's earlier holdout after excluding known function-name collisions. Its irrelevance rule can credit empty or malformed replies. The complete plain reply check is a sensitivity analysis. Its label says nothing about the helpfulness of the response.",
                   "", "The paired columns expose every changed success. Prefixes, repeated tool forms and repeated views of the same requests are dependent. No overall score is computed."])
    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--adapter-sha", required=True)
    parser.add_argument("--config-sha", required=True)
    args = parser.parse_args()
    if hashlib.sha256((ROOT/"job/manifest.json").read_bytes()).hexdigest() != PROBE_PIN:
        raise ValueError("Unexpected probe manifest")
    data = json.loads(args.report.read_bytes())
    if isinstance(data, dict) and "report" in data:
        data = data["report"]
    if isinstance(data, dict) and "probe" in data:
        data = data["probe"]
    print(summary(data, args.adapter_sha, args.config_sha), end="")


if __name__ == "__main__":
    main()
