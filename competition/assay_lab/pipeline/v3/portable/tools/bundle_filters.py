"""Output-neutral filters that keep held-out content out of the inputs bundle (used by assemble_bundle.py).

Each filter takes the original file's bytes and returns (filtered bytes, note). Every filter keeps the original serialisation (verified:
the unfiltered round trip reproduces the original bytes) and removes only content the V3 TRAIN chain never reads in train mode. That the
filters change no output is not argued here but tested: the portable rebuild on the filtered bundle must reproduce all 18 pins
(expected.sha256), including v3_sft.jsonl.
"""
import json


def _ledger(src_root):
    return json.loads((src_root / "assay_lab/v3/ledger/units.json").read_text())


def _roundtrip(raw: bytes, obj, **kw) -> bytes:
    out = json.dumps(obj, **kw).encode()
    assert out == raw, "original does not round-trip under the expected json style; refusing to filter"
    return out


def canon_brca_v3_train_only(raw: bytes, src_root):
    """v3/v2/data/canon_brca.json: keep records with split == 'train' (v2/code/gen.py load_sources('train') keeps exactly these,
    in file order; rids are stored per record). Drops the ho_open and ho_sealed BRCA lines."""
    d = json.loads(raw)
    _roundtrip(raw, d, separators=(",", ":"))
    n = len(d["records"])
    d["records"] = [r for r in d["records"] if r["split"] == "train"]
    return json.dumps(d, separators=(",", ":")).encode(), f"kept {len(d['records'])} of {n} records (split == train); origin unchanged"


def canon_brca_v2_train_lines_only(raw: bytes, src_root):
    """assay_lab/v2/data/canon_brca.json: keep records whose line the V3 ledger labels 'train' (kill/code/kgen.py Brca('train') keeps
    exactly these, by ledger brca_lines[line] == split). Drops held-out, dev and banned lines."""
    d = json.loads(raw)
    _roundtrip(raw, d, separators=(",", ":"))
    lab = _ledger(src_root)["brca_lines"]
    n = len(d["records"])
    d["records"] = [r for r in d["records"] if lab.get(r["line"]) == "train"]
    return json.dumps(d, separators=(",", ":")).encode(), f"kept {len(d['records'])} of {n} records (V3 ledger line label == train); origin unchanged"


def wording_train_pool_only(raw: bytes, src_root):
    """strings/registry.d/wording.jsonl: drop the lines whose entry has pool == 'eval' (the held-out eval wording pool; train-mode
    rerender never draws from it and refuses an eval string). Other lines are kept byte for byte."""
    lines = raw.decode().split("\n")
    keep, n_eval = [], 0
    for ln in lines:
        if ln.strip() and json.loads(ln).get("pool") == "eval":
            n_eval += 1
            continue
        keep.append(ln)
    return "\n".join(keep).encode(), f"dropped {n_eval} eval-pool lines, kept {sum(1 for x in keep if x.strip())}"


def eval_retry_empty(raw: bytes, src_root):
    """wording/eval_retry.json: ship it empty ({}). Every key is a held-out render: '<source episode_id>' = eval render, 'train:<source
    episode_id>' = train-wording render of a held-out source episode (the one such key is an ho_open v2 case). Train mode (the only
    mode the chain runs) looks up 'train:' + <train episode_id>, which never matches, so it uses retry 0 for every episode either way.
    rerender reads the file whenever --eval-retry is given, so the file must exist."""
    d = json.loads(raw)
    _roundtrip(raw, d, indent=0)
    return json.dumps({}, indent=0).encode(), f"emptied: dropped all {len(d)} keys (held-out renders)"


def partition_train_only(raw: bytes, src_root):
    """cellpainting/data/compound_partition.json: empty the eval lists (moa_eval, cmp_eval, cmp_eval_core). The train chain's ledger
    (ledger.py) labels train compounds from moa_train + cmp_train_core; an eval compound in a train episode is then 'unknown', which the
    ledger also rejects (fail closed)."""
    d = json.loads(raw)
    _roundtrip(raw, d, indent=1)
    gone = {k: len(d[k]) for k in ("moa_eval", "cmp_eval", "cmp_eval_core")}
    for k in gone:
        d[k] = []
    return json.dumps(d, indent=1).encode(), f"emptied eval lists {gone}"


def slot_spec_drop_examples(raw: bytes, src_root):
    """v2/slot_spec.json, kill/slot_spec.json: delete every 'example' / 'example_slots' entry (documentation: one filled-in claim
    per frame). Two of them
    are the claims of ho_open held-out items (v2 AT_LEAST_K/line and kill M2:kofn: k-of-n claims over the ho_open BRCA lines).
    rerender.py, the only reader, uses frames_in_use, frames and tags only."""
    tail = b"\n" if raw.endswith(b"\n") else b""
    d = json.loads(raw)
    _roundtrip(raw[:len(raw) - len(tail)], d, indent=1, ensure_ascii=False)
    n = 0

    def strip(x):
        nonlocal n
        if isinstance(x, dict):
            for k in [k for k in x if k.startswith("example")]:  # 'example' and 'example_slots'
                del x[k]
                n += 1
            for v in x.values():
                strip(v)
        elif isinstance(x, list):
            for v in x:
                strip(v)
    strip(d)
    return json.dumps(d, indent=1, ensure_ascii=False).encode() + tail, f"deleted {n} 'example'/'example_slots' entries"
