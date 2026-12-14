"""Model inputs for the corpus-2 teacher sample (PREREG_CORPUS2.md section 4): EXACTLY the Methods test's inputs, built by
importing ../gateA_methods/build_inputs.py and common_m.py unchanged, with the methods_dev substitution pattern (common2.setup_builder:
claim lookup -> the selection's claim views; units -> the run's units file; FULLTEXT -> the run's full-text dir). The record field
'episode_id' holds the claim id, so the existing runners (run_gen.py, gatea_baseten.py) read it unchanged.
Usage: python3 -I -B build_inputs2.py --work WORKDIR
  reads WORKDIR/SOURCES.json (units + full-text dir written by pool2.py; the units file hash must still match) and selection.jsonl
  -> WORKDIR/inputs_all.jsonl (every selected claim, selection order), inputs_val.jsonl (split 'val'), input_stats.json
A claim whose built input has no Methods text (chars_methods == 0) is dropped and counted (pool2.py already applied the same
builder, so this should be 0)."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

sys.path.insert(0, str(C2.MD))
import build_inputs_dev as BID  # noqa: E402  (unchanged: stats_of)

B, CM = C2.B, C2.CM
assert BID.B is B and BID.CM is CM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    w = C2.guard_path(a.work)
    src = json.loads((w / "SOURCES.json").read_text())
    assert C2.sha_file(src["units"]) == src["units_sha256"], "units file changed since pool2.py ran: rerun the pool stage"
    units = {u["unit_id"]: u for u in C2.read(src["units"])}
    view = C2.setup_builder(units, src["fulltext"])
    sel = C2.read(w / "selection.jsonl")
    built, dropped = {}, Counter()
    cur = None
    for x in sorted(sel, key=lambda x: (x["paper"], x["claim_id"])):
        if x["paper"] != cur:
            CM.paper.cache_clear()
            view.clear()
            cur = x["paper"]
        view[x["claim_id"]] = C2.claim_view(x)
        r = B.build(x["claim_id"])
        assert r["episode_id"] == x["claim_id"]
        if r["stats"]["chars_methods"] == 0:
            dropped["no_methods_text"] += 1
            continue
        r.update(claim_id=x["claim_id"], split=x["split"], pool=x["pool"], stratum=x["stratum"], licence=x["licence"],
                 claim_type=x["claim_type"], doi=x.get("doi"))
        built[x["claim_id"]] = r
    CM.paper.cache_clear()
    rows = [built[x["claim_id"]] for x in sel if x["claim_id"] in built]  # selection order
    val = [r for r in rows if r["split"] == "val"]
    C2.write(w / "inputs_all.jsonl", rows)
    C2.write(w / "inputs_val.jsonl", val)
    st = {"selected": len(sel), "built": len(rows), "dropped": dict(dropped),
          "all": BID.stats_of(rows), "val": BID.stats_of(val),
          "train": BID.stats_of([r for r in rows if r["split"] == "train"]),
          "main": BID.stats_of([r for r in rows if r["pool"] == "main"]),
          "broad": BID.stats_of([r for r in rows if r["pool"] == "broad"]), "caps": B.CAP}
    C2.write_json(w / "input_stats.json", st)
    print(json.dumps({k: (v if k in ("selected", "built", "dropped") else {kk: v[kk] for kk in ("n", "papers", "source_found",
                                                                                                  "methods_fallback", "no_methods_text",
                                                                                                  "total_chars_median", "total_chars_max")})
                      for k, v in st.items() if k != "caps"}, indent=1))


if __name__ == "__main__":
    main()
