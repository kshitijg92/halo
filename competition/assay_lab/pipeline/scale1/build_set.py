"""SCALE-1 claim set (PLAN_SCALE1.md section 2). CPU only, $0. Reads no model output except the run2 teacher labels' claim ids
(which claims already carry a Baseten label) and run2's prompt/input records for the S1 sample.

Writes
  work/selection.jsonl      all 4,417 held-out claims (pool record + pool, split 'scale', sel_rank), seeded order
  work/SOURCES.json         copy of corpus2_pool/run2/SOURCES.json (build_inputs2.py re-checks the units hash)
  work_neb/selection.jsonl  the held-out claims WITHOUT a run2 teacher label (Nebius labels them in S2)
  work_neb/SOURCES.json
  work_s1/inputs_all.jsonl, work_s1/prompts_nem_p1.jsonl   the S1 sample: 200 of the 1,118 Baseten-labelled held-out claims
                            (seeded), with run2's EXACT input and prompt records (byte-identical lines)
  SET_STATS.json            counts, exclusions, hashes
Usage: python3 -I -B build_set.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

AL = Path("/workspace/participant/halo-assay-investigator/assay_lab")
HERE = AL / "scale1"
RUN2 = AL / "corpus2_pool/run2"
R3_META = AL / "methods_train/data_r3/sft_extract_reasoning_open_train.jsonl.meta.jsonl"
VAL_IDS = AL / "methods_train/data/corpus2_val_paper_ids.txt"
SEED = 20261208
N_S1 = 200
for p in (RUN2, R3_META, VAL_IDS, HERE):
    assert "final" not in str(p) and "/sealed/" not in str(p)


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def rank(tag, cid):
    return hashlib.sha256(f"{tag}|{SEED}|{cid}".encode()).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    pm, pb = read(RUN2 / "pool_main.jsonl"), read(RUN2 / "pool_broad.jsonl")
    pool = [dict(x, pool="main") for x in pm] + [dict(x, pool="broad") for x in pb]
    assert len({x["claim_id"] for x in pool}) == len(pool)
    r3 = {json.loads(x)["paper"] for x in R3_META.read_text().splitlines() if x.strip()}
    val = set(VAL_IDS.read_text().split())
    held = [x for x in pool if x["paper"] not in r3 and x["paper"] not in val]
    for x in held:
        x["split"] = "scale"
        x["sel_rank"] = rank("scale1", x["claim_id"])
    held.sort(key=lambda x: x["sel_rank"])
    tl = {r["claim_id"]: r for r in read(RUN2 / "teacher_labels.jsonl")}
    labelled = [x for x in held if x["claim_id"] in tl]
    unlab = [x for x in held if x["claim_id"] not in tl]
    for d, rows in (("work", held), ("work_neb", unlab)):
        write(HERE / d / "selection.jsonl", rows)
        shutil.copyfile(RUN2 / "SOURCES.json", HERE / d / "SOURCES.json")
    # S1: 200 of the labelled held-out claims (agreed and disagreed alike), with run2's exact records
    s1 = sorted(labelled, key=lambda x: rank("s1", x["claim_id"]))[:N_S1]
    s1_ids = {x["claim_id"] for x in s1}
    inp_lines = [ln for ln in (RUN2 / "inputs_all.jsonl").read_text(encoding="utf-8").splitlines()
                 if ln.strip() and json.loads(ln)["claim_id"] in s1_ids]
    pr_lines = [ln for ln in (RUN2 / "prompts_nem_p1.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln)["episode_id"] in s1_ids]
    assert len(inp_lines) == N_S1 and len(pr_lines) == 2 * N_S1, (len(inp_lines), len(pr_lines))
    (HERE / "work_s1").mkdir(parents=True, exist_ok=True)
    (HERE / "work_s1/inputs_all.jsonl").write_text("\n".join(inp_lines) + "\n", encoding="utf-8")
    (HERE / "work_s1/prompts_nem_p1.jsonl").write_text("\n".join(pr_lines) + "\n", encoding="utf-8")
    pc = Counter(x["paper"] for x in held)
    st = {
        "seed": SEED, "pool_main": len(pm), "pool_broad": len(pb),
        "excluded_papers": {"r3_train": len(r3), "corpus2_val": len(val)},
        "held_out": {"claims": len(held), "papers": len(pc), "by_pool": dict(Counter(x["pool"] for x in held)),
                     "by_licence": dict(Counter(x["licence"] for x in held)),
                     "claims_per_paper_max": max(pc.values()), "papers_over_8": sum(c > 8 for c in pc.values())},
        "baseten_labelled": {"claims": len(labelled),
                             "agree": sum(tl[x["claim_id"]]["teacher_label"] is not None for x in labelled),
                             "by_pool": dict(Counter(x["pool"] for x in labelled))},
        "nebius_to_label": {"claims": len(unlab), "records": 2 * len(unlab), "by_pool": dict(Counter(x["pool"] for x in unlab))},
        "s1": {"claims": len(s1), "baseten_agree": sum(tl[c]["teacher_label"] is not None for c in s1_ids),
               "baseten_out": sum(tl[c]["teacher_label"] == "out_of_scope" for c in s1_ids)},
        "sha256": {"work/selection.jsonl": sha_file(HERE / "work/selection.jsonl"),
                   "work_neb/selection.jsonl": sha_file(HERE / "work_neb/selection.jsonl"),
                   "work_s1/inputs_all.jsonl": sha_file(HERE / "work_s1/inputs_all.jsonl"),
                   "work_s1/prompts_nem_p1.jsonl": sha_file(HERE / "work_s1/prompts_nem_p1.jsonl"),
                   "run2/teacher_labels.jsonl": sha_file(RUN2 / "teacher_labels.jsonl")},
    }
    (HERE / "SET_STATS.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
