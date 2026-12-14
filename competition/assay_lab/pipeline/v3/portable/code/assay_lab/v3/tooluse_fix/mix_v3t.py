"""V3T step 6 (local CPU, agentenv venv): tooluse_fix/v3t_sft.jsonl = V3's 11,991 rows, byte-identical and in the same order, with the
rehearsal rows inserted at seeded positions.

Scheme (deterministic, seed 20261202, stdlib random): N = 11,991 + K; slots = random.Random(SEED).sample(range(N), K) (the positions the
rehearsal rows take); the rehearsal rows are put in the order of a second draw from the same generator (rng.shuffle of their file order)
and written into those slots; every other position takes the next V3 row in V3's own order. This is the same kind of scheme as mix_v3.py
(a seeded order that only fixes the file's sha256): Halo's trainer shuffles the rows again with the run seed.
Checks (all asserted): deleting the rehearsal lines gives back v3_sft.jsonl byte for byte (sha256 9eccdd1e...); the rehearsal lines in the
mix are exactly the rows file's lines; no line occurs twice; token counts of EVERY row under Halo's tokenisation (v3/train/tokens.py Halo
class), with V3's part equal to V3_SFT_MANIFEST.json's row_tokens_total, and 0 rows over max_length 3072 (Halo drops such rows, which the
fixed max_steps would not reveal); one completion span per assistant turn on every rehearsal row.
Writes: v3t_sft.jsonl, v3t_sft.jsonl.meta.jsonl (line-aligned: V3 rows -> {"v3t_pos", "source": "v3", "v3_line"} pointing into V3's own
sidecar; rehearsal rows -> their build_rows meta + v3t_pos), V3T_SFT_MANIFEST.json (incl. schedule_v3.plan(N)).
Run: <python of portable/requirements.txt> -I -B mix_v3t.py   (PORTABLE (path): was a home-directory venv)"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3t_common as V  # noqa: E402
sys.path.insert(0, str(V.ROOT / "assay_lab/v3/train"))
from schedule_v3 import plan  # noqa: E402

SEED = 20261202
V3_FILE = V.ROOT / "assay_lab/v3/train/v3_sft.jsonl"
V3_SHA = "9eccdd1ea39a9dc9ed80d07b6d248df5e41c57bc6255474bcd1e7a1d16e1c5ea"
V3_ROWS = 11991
MAXLEN = 3072


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(HERE / "rows/tooluse_rehearsal.jsonl"))
    ap.add_argument("--out", default=str(HERE / "v3t_sft.jsonl"))
    ap.add_argument("--skip-tokens", action="store_true", help="stdlib-only rebuild (no token recount)")
    ap.add_argument("--manifest", default=str(HERE / "V3T_SFT_MANIFEST.json"))
    a = ap.parse_args()
    vb = V3_FILE.read_bytes()
    assert V.sha_text(vb.decode()) == V3_SHA and vb.endswith(b"\n")
    v3 = vb.decode().split("\n")[:-1]
    assert len(v3) == V3_ROWS
    reh = [x for x in Path(a.rows).read_text().split("\n") if x]
    rmeta = [json.loads(x) for x in Path(a.rows + ".meta.jsonl").read_text().splitlines() if x.strip()]
    assert len(reh) == len(rmeta)
    assert not set(reh) & set(v3), "a rehearsal row equals a V3 row"
    k, n = len(reh), V3_ROWS + len(reh)
    rng = random.Random(SEED)
    slots = set(rng.sample(range(n), k))
    order = list(range(k))
    rng.shuffle(order)
    out_lines, metas, vi, ri = [], [], 0, 0
    for pos in range(n):
        if pos in slots:
            j = order[ri]
            ri += 1
            out_lines.append(reh[j])
            metas.append({**rmeta[j], "v3t_pos": pos, "source": "tooluse"})
        else:
            out_lines.append(v3[vi])
            metas.append({"v3t_pos": pos, "source": "v3", "v3_line": vi})
            vi += 1
    assert vi == V3_ROWS and ri == k
    data = "".join(x + "\n" for x in out_lines)
    # checks
    back = "".join(x + "\n" for x, m in zip(out_lines, metas) if m["source"] == "v3")
    assert V.sha_text(back) == V3_SHA, "deleting the rehearsal lines does not give back v3_sft.jsonl"
    assert sorted(x for x, m in zip(out_lines, metas) if m["source"] == "tooluse") == sorted(reh)
    assert len(set(out_lines)) == n, "duplicate line"
    outp = Path(a.out)
    outp.write_text(data)
    Path(a.out + ".meta.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metas))
    man = {"tool": "assay_lab/v3/tooluse_fix/mix_v3t.py", "tool_sha256": V.sha_file(__file__),
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "seed": SEED,
           "method": "V3 rows byte-identical in V3 order; rehearsal rows at random.Random(SEED).sample(range(N), K) positions, in rng.shuffle order",
           "v3_file": str(V3_FILE.relative_to(V.ROOT)), "v3_sha256": V3_SHA, "v3_rows": V3_ROWS,
           "rehearsal_file": str(Path(a.rows).resolve().relative_to(V.ROOT)), "rehearsal_sha256": V.sha_file(a.rows), "rehearsal_rows": k,
           "file": str(outp.resolve().relative_to(V.ROOT)), "sha256": V.sha_file(outp), "meta_sha256": V.sha_file(a.out + ".meta.jsonl"),
           "rows": n, "deleting_rehearsal_gives_v3_sha": True, "duplicate_lines": 0,
           "rehearsal_first_last_pos": [min(slots), max(slots)], "schedule": plan(n)}
    if not a.skip_tokens:
        H = V.halo()
        full, trained, over, bad_spans = {"v3": 0, "tooluse": 0}, {"v3": 0, "tooluse": 0}, 0, 0
        mx = {"v3": 0, "tooluse": 0}
        for line, m in zip(out_lines, metas):
            msgs = json.loads(line)["messages"]
            _, ids = H.encode(msgs)
            lab, spans = H.labels(ids)
            src = m["source"]
            full[src] += len(ids)
            trained[src] += sum(x != -100 for x in lab)
            mx[src] = max(mx[src], len(ids))
            over += len(ids) > MAXLEN
            bad_spans += len(spans) != sum(x["role"] == "assistant" for x in msgs)
        v3man = json.loads((V.ROOT / "assay_lab/v3/train/V3_SFT_MANIFEST.json").read_text())
        assert full["v3"] == v3man["row_tokens_total"], (full["v3"], v3man["row_tokens_total"])
        assert over == 0 and bad_spans == 0, (over, bad_spans)
        man["tokens"] = {"method": "assay_lab/v3/train/tokens.py Halo class (Halo 1.3.0 row tokenisation, validated on Halo's collator dump)",
                         "row_tokens_per_pass": full, "row_tokens_total": sum(full.values()), "trained_tokens_per_pass": trained,
                         "max_row_tokens": mx, "rows_over_3072": over, "rows_with_spans_ne_assistant_turns": bad_spans,
                         "v3_part_equals_V3_SFT_MANIFEST_row_tokens_total": True,
                         "rehearsal_token_share": round(full["tooluse"] / sum(full.values()), 4)}
    Path(a.manifest).write_text(json.dumps(man, indent=1))
    print(json.dumps({k2: man[k2] for k2 in ("rows", "sha256", "schedule")} | ({"tokens": man["tokens"]} if "tokens" in man else {}), indent=1))


if __name__ == "__main__":
    main()
