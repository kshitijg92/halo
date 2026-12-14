"""Run 2a training mix (PREREG_RUN2.md): keep every main-pool row; keep broad-pool rows up to one third of the main-pool count
(so broad <= 25% of the set), chosen in sha256(episode_id) order. Rows and their meta lines stay paired and in input order.
Usage: mix_2a.py IN.jsonl OUT.jsonl"""
import sys
sys.dont_write_bytecode = True
import hashlib, json  # noqa: E401,E402
TL = "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool/run2/teacher_labels.jsonl"
pool = {json.loads(l)["claim_id"]: json.loads(l)["pool"] for l in open(TL)}
src, out = sys.argv[1], sys.argv[2]
rows = open(src).read().splitlines(); meta = open(src + ".meta.jsonl").read().splitlines()
assert len(rows) == len(meta)
ids = [json.loads(m)["episode_id"] for m in meta]
main = [i for i, e in enumerate(ids) if pool[e] == "main"]; broad = [i for i, e in enumerate(ids) if pool[e] == "broad"]
cap = len(main) // 3
keep_b = set(sorted(broad, key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())[:cap])
keep = [i for i in range(len(rows)) if i in set(main) or i in keep_b]
with open(out, "w") as f, open(out + ".meta.jsonl", "w") as g:
    for i in keep:
        f.write(rows[i] + "\n"); g.write(meta[i] + "\n")
sc = lambda idx: sum(json.loads(meta[i])["teacher_scope"] == "out_of_scope" for i in idx)
print(json.dumps({"in": len(rows), "main": len(main), "broad": len(broad), "broad_kept": len(keep_b), "out": len(keep),
                  "out_of_scope": sc(keep), "out_of_scope_share": round(sc(keep) / len(keep), 3)}))
