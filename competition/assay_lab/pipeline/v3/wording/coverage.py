"""Coverage of the wording pools for the frames the builders actually use (counts only, no text printed).

For every claim frame occurrence in the given builder files, the signature (family, spec key, stored slot form, tags,
needs an init-capable start) is counted together with the number of compatible registry strings per bucket
(agent_frozen / frozen / agent / nebius / eval), using rerender.py's own compatibility rule. A signature with no
eval string would abort held-out re-rendering; one with no nebius string falls back to other train buckets.

  python3 -I -B wording/coverage.py growth/train.jsonl growth/ho_open.jsonl cp/... v2/... kill/...
"""
import json
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/strings")
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/wording")
import registry  # noqa: E402
import rerender as RR  # noqa: E402
import slotgroups as SG  # noqa: E402

BUCKETS = ("frozen", "agent", "agent_frozen", "nebius", "eval")


def nodes(lib, fam, cr):
    """(spec key, orig_id, available slots, need_init) for every swappable frame of one claim_render."""
    if isinstance(cr, list):
        out = [(lib.key_of(fam, cr[0]["string_id"]), cr[0]["string_id"], cr[0]["slots"], False)]
        for p in cr[1:]:
            out.append((lib.key_of(fam, p["string_id"]), p["string_id"], p["slots"], "lead"))
        return out
    out = []

    def walk(n):
        for p in n.get("parts") or []:
            walk(p)
        k = lib.key_of(fam, n["string_id"])
        if k != "WRAP":
            out.append((k, n["string_id"], n["slots"], False))
    walk(cr)
    return out


def main(files):
    lib = RR.Lib()
    sig_n, sig_cnt = Counter(), {}
    for f in files:
        split = f.split("/")[-1].split(".")[0]
        for line in open(f):
            if not line.strip():
                continue
            ep = json.loads(line)
            fam = ep["family"]
            for key, oid, avail, need in nodes(lib, fam, ep["claim_render"]):
                form = "|".join(sorted(SG.collapse(fam, key, registry.slots_of(lib.reg[oid]["text"]))))
                stored = "|".join(sorted(registry.slots_of(lib.reg[oid]["text"])))
                tags = "|".join(sorted(t for c in lib.cls_tags(oid) for t in c))
                sig = (fam, key, stored, tags, "init?" if need else "")
                sig_n[(split,) + sig] += 1
                if sig not in sig_cnt:
                    sig_cnt[sig] = {b: len(RR.compatible(lib, fam, key, oid, avail, b)) for b in BUCKETS}
                    if need:
                        sig_cnt[sig].update({f"{b}_init": len(RR.compatible(lib, fam, key, oid, avail, b, True))
                                             for b in ("agent_frozen", "nebius", "eval")})
    rows, gaps = [], defaultdict(list)
    for k, n in sorted(sig_n.items()):
        split, sig = k[0], k[1:]
        c = sig_cnt[sig]
        rows.append({"split": split, "family": sig[0], "key": sig[1], "stored_slots": sig[2], "tags": sig[3],
                     "lead_part": bool(sig[4]), "occurrences": n, **c})
        if c["eval"] == 0:
            gaps["no_eval_string"].append(f"{split}:{sig[0]}:{sig[1]}:{sig[2]}:{sig[3]}")
        if c["nebius"] == 0:
            gaps["no_nebius_train_string"].append(f"{split}:{sig[0]}:{sig[1]}:{sig[2]}:{sig[3]}")
        if sig[4] and c.get("eval_init", 1) == 0:
            gaps["no_init_capable_eval_string_for_a_lead_part"].append(f"{split}:{sig[0]}:{sig[1]}:{sig[2]}:{sig[3]}")
    return rows, {k: sorted(set(v)) for k, v in gaps.items()}


if __name__ == "__main__":
    rows, gaps = main(sys.argv[1:])
    print(json.dumps({"signatures": len(rows), "min_eval": min((r["eval"] for r in rows), default=None),
                      "min_nebius": min((r["nebius"] for r in rows), default=None), "gaps": gaps}, indent=1))
