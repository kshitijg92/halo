"""Model inputs for the dev set (PREREG_DEV.md section 2): EXACTLY the Methods test's inputs, built by importing
../gateA_methods/build_inputs.py and common_m.py unchanged. The only substitution is the claim lookup: common_m.claim_for_episode
(the test-episode join) is replaced, in this process only, by a lookup over pool claims keyed by the dev id. Where the screen
line or drug is unresolved, the claim view carries the extracted name (the CLAIM block then reads 'X -> screen cell line: X').
The record field 'episode_id' holds the dev id, so the existing runners (run_gen.py, gatea_baseten.py) read it unchanged.
Usage: python3 -I -B build_inputs_dev.py   -> inputs_dev.jsonl, inputs_ext.jsonl, inputs_train.jsonl, input_stats.json"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import statistics  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402

sys.path.insert(0, str(D.CSCODE))
import csguard  # noqa: E402

csguard.install()
sys.path.insert(0, str(D.GM))
import build_inputs as B  # noqa: E402  (unchanged)
import common_m as CM  # noqa: E402  (unchanged; the same module object as B.C)

assert B.C is CM


def claim_view(x):
    return {"unit_id": x["unit_id"], "paper": x["paper"], "unit_kind": x["unit_kind"], "sentence": x["sentence"],
            "extracted": x["extracted"], "line": x["line_shown"], "drug": x["drug_shown"]}


def stats_of(rows):
    def med(k):
        v = [r["stats"][k] for r in rows]
        return statistics.median(v) if v else None
    tot = sorted(r["stats"]["chars_claim"] + r["stats"]["chars_paper_text"] for r in rows)
    fb = [r for r in rows if r["stats"]["methods_fallback"]]
    tr = Counter("+".join(r["stats"]["global_trims"]) or "untrimmed" for r in rows)
    return {"n": len(rows), "papers": len({r["paper"] for r in rows}),
            "source_found": sum(bool(r["stats"].get("source_found")) for r in rows),
            "table_rows": sum(r["unit_kind"] == "table_row" for r in rows),
            "table_row_found": sum(bool(r["stats"].get("row_found")) for r in rows),
            "methods_fallback": len(fb), "methods_fallback_papers": len({r["paper"] for r in fb}),
            "no_methods_text": sum(r["stats"]["chars_methods"] == 0 for r in rows),
            "methods_lt_400_chars": sum(r["stats"]["chars_methods"] < 400 for r in rows),
            "has_linked": sum(r["stats"]["n_linked"] > 0 for r in rows),
            "trims": dict(tr.most_common()),
            "median_chars": {k: med("chars_" + k) for k in ("claim", "source", "linked", "methods", "paper_text")},
            "total_chars_median": statistics.median(tot) if tot else None, "total_chars_max": tot[-1] if tot else None,
            "total_chars_min": tot[0] if tot else None}


def main():
    pool = [dict(x) for x in D.read(D.HERE / "pool.jsonl")]
    ext = [dict(x) for x in D.read(D.HERE / "pool_ext.jsonl")]
    view = {x["dev_id"]: claim_view(x) for x in pool + ext}
    assert len(view) == len(pool) + len(ext)
    CM.claim_for_episode = lambda: view  # the single substitution (this process only; common_m.py is not modified)
    out = {"dev": [], "train": [], "ext": []}
    for fam, xs in (("pool", pool), ("ext", ext)):
        for x in xs:
            r = B.build(x["dev_id"])
            assert r["episode_id"] == x["dev_id"]
            r.update(dev_id=x["dev_id"], family=fam, split=x["split"], source_fail=x["source_fail"],
                     line_status=x["line_status"], licence=x["licence"])
            if fam == "pool":
                out[x["split"]].append(r)
            elif x["split"] == "dev":
                out["ext"].append(r)
            # ext claims on train papers are not built (opt-in secondary analysis is dev-only); counted below
    n_ext_train = sum(x["split"] == "train" for x in ext)
    for k in ("dev", "train", "ext"):
        D.write(D.HERE / f"inputs_{k}.jsonl", out[k])
    test = [json.loads(x) for x in (D.GM / "inputs_methods.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    st = {"dev": stats_of(out["dev"]), "train": stats_of(out["train"]), "ext": stats_of(out["ext"]),
          "test_inputs_methods_for_comparison": stats_of(test), "ext_claims_on_train_papers_not_built": n_ext_train,
          "caps": B.CAP}
    (D.HERE / "input_stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps({k: v for k, v in st.items() if k != "caps"}, indent=1))


if __name__ == "__main__":
    main()
