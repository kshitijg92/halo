"""Local CPU check of Halo's collated examples (collator_dump.jsonl) against rows rendered locally with overnight_assay/chat.jinja
(same tokenizer files, sha-checked). For each dumped example: (1) input_ids must equal some row's rendered token ids exactly;
(2) the unmasked labels must be exactly the row's target reply tokens + <|im_end|> (151645), at the target's position, with label == input id.
Usage: python -I -B check_dump.py <dump.jsonl> <rows.jsonl> [more rows.jsonl]"""
import hashlib, json, sys
from transformers import AutoTokenizer
TOKDIR = "/workspace/participant/halo-assay-investigator/day1_tests/assay_v2/hf/qwen3-8b"
assert hashlib.sha256(open(f"{TOKDIR}/tokenizer.json", "rb").read()).hexdigest().startswith("aeb13307")
tok = AutoTokenizer.from_pretrained(TOKDIR)
tok.chat_template = open("/workspace/participant/halo-assay-investigator/overnight_assay/chat.jinja").read()
dump = [json.loads(l) for l in open(sys.argv[1])]
index = {}
for path in sys.argv[2:]:
    for i, l in enumerate(open(path)):
        m = json.loads(l)["messages"]
        ids = tok(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)["input_ids"]
        index.setdefault(tuple(ids), (path.split("/")[-1], i, m[-1]["content"]))
HDR = tok("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]
res = {"examples": len(dump), "input_ids_match_row": 0, "labels_exactly_target_plus_im_end": 0,
       "labels_exactly_header_plus_target_plus_im_end": 0, "header_tokens": len(HDR), "failures": []}
for k, d in enumerate(dump):
    key = tuple(d["input_ids"])
    hit = index.get(key)
    if not hit:
        res["failures"].append({"k": k, "why": "no row with identical input_ids", "len": len(key)}); continue
    res["input_ids_match_row"] += 1
    tgt = tok(hit[2] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    unm = [(p, lab) for p, lab in enumerate(d["labels"]) if lab != -100]
    pos = [p for p, _ in unm]
    labs = [lab for _, lab in unm]
    n = len(key)
    # the target + <|im_end|> sits right before the final '\n'
    ok = labs == tgt and pos == list(range(n - 1 - len(tgt), n - 1)) and all(d["input_ids"][p] == lab for p, lab in unm)
    tgt2 = HDR + tgt
    ok2 = labs == tgt2 and pos == list(range(n - 1 - len(tgt2), n - 1)) and all(d["input_ids"][p] == lab for p, lab in unm)
    if ok:
        res["labels_exactly_target_plus_im_end"] += 1
    elif ok2:
        res["labels_exactly_header_plus_target_plus_im_end"] += 1
    else:
        res["failures"].append({"k": k, "row": hit[:2], "unmasked": len(labs), "expected": len(tgt),
                                "unmasked_text": tok.decode(labs)[:200], "pos_first_last": [pos[:1], pos[-1:]], "n": n})
print(json.dumps(res, indent=1))
