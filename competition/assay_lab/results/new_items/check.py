"""An invented input example and local structural checks for custom dev sets. No model or network used."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assay_eval import cp_runner as cp, growth_runner as gr, paths
import growth as G


def need(test, message):
    if not test:
        raise ValueError(message)


def encode(x):
    return (json.dumps(x, ensure_ascii=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def expected(root):
    layouts = paths.growth_layouts(root, "dev")
    public, key = paths.cp_sets(root, "dev")["pairs"]
    return [layouts["challenge"], layouts["regular"], layouts["challenge"].with_name("hidden.jsonl"),
            public, key, *paths.cp_data_files(root, "dev")]


def example(root):
    """Tiny plumbing fixture. No empirical observations or model predictions."""
    root.mkdir(mode=0o700, exist_ok=False)
    challenge, regular, gold, public, key, item, values = expected(root)
    a = dict(case_id="dev_a", budget=2, claim="For the fictional record Blue the absolute-loss comparison holds.",
             rule_text=G.RULE_TEXT, menu=G.MENU, description=dict(table=[
                 ["ref","name","endpoint"], ["r1","Amber",4], ["r2","Blue",7]]))
    b = dict(a, description=dict(table=[a["description"]["table"][i] for i in (0,2,1)]))
    h = dict(case_id="dev_a", target="r2", rule="loss", verdict="refuted",
             controls={"r1":{"time_zero":5,"vehicle":14}, "r2":{"time_zero":6,"vehicle":15}})
    ids = ["A"]
    outcomes = {cp.menu.ref_of(k, v): {"error":"No extra data in this fictional example."}
                for k,v in cp.menu.all_engine_calls(ids)}
    outcomes["inspect:layout"] = {"label_count":3}
    outcomes["inspect:acquisitions"] = {"rows":[{"Acquisition_ID":"A"}]}
    pair = []
    refs = []
    for i in (0,1):
        pair.append(dict(case_id="dev_z"+str(i), item_id="mock",
                         claim="The label_count in the layout record is "+str(3+i)+".",
                         description="This fictional inventory uses exact integer equality. Inspect the recorded layout."))
        refs.append(dict(case_id=pair[-1]["case_id"], pair_id="same-record",
                         verdict=("supported","refuted")[i],
                         decisive=[[dict(ref="inspect:layout", field="label_count")]]))
    sources = [[a],[b],[h],pair,refs,[dict(item_id="mock",acquisitions=[dict(Acquisition_ID="A")])],[{"mock":outcomes}]]
    for path, data in zip(expected(root), sources, strict=True):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(b"".join(map(encode,data)))


def unique(pairs):
    need(len(dict(pairs))==len(pairs), "Duplicate JSON key.")
    return dict(pairs)


def number(v):
    return v is None or type(v) in (float,int) and math.isfinite(v)


def index(items, field):
    keys = {r[field]:r for r in items}
    need(len(keys)==len(items) and items and all(isinstance(x,str) and x.strip() for x in keys),
         "Empty list or duplicate or missing ID.")
    return keys


def validate(root):
    # These seven files define this two-family dev layout. Ignore no optional files silently.
    paths.check_envs()
    manifest = {}
    data = []
    for p in expected(root):
        need(p.is_file() and p.absolute()==p.resolve(), "Missing input or symbolic link.")
        raw = p.read_bytes()
        manifest[p.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
        lines = raw.decode().splitlines()
        items = [json.loads(s, object_pairs_hook=unique) for s in (lines if p.suffix==".jsonl" else [raw])]
        need(all(isinstance(x,dict) for x in items), "JSON objects required.")
        data.append(items)
    for p in (paths.growth_layouts(root,"dev")["paraphrase"],*paths.cp_sets(root,"dev")["paraphrase_units"]):
        need(not p.exists(), "Keep optional paraphrase inputs separate.")
    sums = root/"SHA256SUMS"
    if sums.exists():
        need(sums.is_file() and sums.absolute()==sums.resolve(), "Expected local manifest.")
        pinned = unique([(name.lstrip("*"),h) for h,name in (s.split(None,1) for s in sums.read_text().splitlines() if s.strip())])
        need(all(pinned.get(k)==v for k,v in manifest.items()),"Checksum mismatch.")
    a,b,hidden,public,keys,items,outs = data
    labels = index(hidden, "case_id")
    fields = {"time_zero","vehicle"}
    seen = {}
    for layout in (a,b):
        need(list(index(layout,"case_id"))==list(labels),"Growth case order differs.")
        for case in layout:
            k = case["case_id"]
            h = labels[k]
            table = G.records(case)
            rows = index(table,"ref")
            need(case["budget"]==2 and k.startswith("dev_") and h["target"] in rows, "Bad budget or target.")
            need(set(rows)==set(h["controls"]),"Control rows do not line up.")
            need(all(number(r["endpoint"]) and r["endpoint"] is not None for r in table), "Need finite endpoints.")
            need(all(fields<=set(v) and all(number(v[f]) for f in fields) for v in h["controls"].values()), "Incomplete controls.")
            facts = {r:v["endpoint"] for r,v in rows.items()}
            need(seen.setdefault(k,facts)==facts, "The two layouts disagree on their observations.")
            v = G.decide(h["rule"], facts[h["target"]], h["controls"][h["target"]])
            need(v in G.LABELS and v==h["verdict"],"Inconsistent growth verdict.")
    gold = index(keys,"case_id")
    visible = index(public,"case_id")
    typed = index(items,"item_id")
    need(set(gold)==set(visible),"Missing pair keys.")
    groups = collections.Counter()
    for cid,r in visible.items():
        h = gold[cid]
        groups[(h["pair_id"],h.get("paraphrase_style") or "")] += 1
        need(cid.startswith("dev_") and isinstance(r["claim"],str) and r["claim"].strip(),"Bad dev ID or claim.")
        ids = list(index(typed[r["item_id"]]["acquisitions"],"Acquisition_ID"))
        ref = outs[0][r["item_id"]]
        possible = {cp.menu.ref_of(k,p) for k,p in cp.menu.all_engine_calls(ids)}
        need(possible<=set(ref) and all(type(ref[k]) is dict for k in possible), "Incomplete observation table.")
        need(h["decisive"] and h["verdict"] in G.LABELS, "Missing citation group or label.")
        for group in h["decisive"]:
            need(group, "Empty proof.")
            for obs in group:
                k = obs["ref"]
                need(k in possible and "error" not in ref[k] and obs["field"]!="rows" and obs["field"] in ref[k],
                     "Unreachable citation.")
    need(set(groups.values())=={2}, "A pair must have two different members.")
    return dict(mode="external_dev", official_comparison=False, growth=len(labels), pairs=len(groups), data_sha256=manifest)


def self_test():
    # The scripted transcripts below only exercise the evaluation loop. They are not model answers.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)/"inputs"
        example(root)
        status = validate(root)
        need(status["growth"]==status["pairs"]==1 and len(status["data_sha256"])==7, "Fixture coverage.")
        challenge, regular, hidden, public, key, *_ = expected(root)

        class Tokenizer:
            def apply_chat_template(self, msgs, **kwargs):
                return msgs

        class Replies:
            def new_state(self):
                return {}

            def generate(self, texts, cap, state, keys):
                calls = []
                for k,step in keys:
                    if k=="dev_a":
                        action = (dict(action="control",name="time_zero",args=dict(ref="r2")) if step==0 else
                                  dict(action="verdict",verdict="refuted",evidence=[
                                       dict(ref="r2",field="endpoint",value=7), dict(ref="r2",field="time_zero",value=6)]))
                    elif step==1:
                        action = dict(action="inspect",target="layout")
                    else:
                        action = dict(action="verdict",verdict="supported" if k=="dev_z0" else "refuted",
                                      evidence=[dict(ref="inspect:layout",field="label_count",value=3)])
                    calls.append(dict(raw=json.dumps(action),new_tokens=1))
                return calls

        for path in [challenge,regular]:
            records,_,_ = gr.run_layout(Replies(),Tokenizer(),path)
            need(gr.score_layout(records)["strict"]==1,"Unusable growth case.")
        rec,_ = cp.run_set(Replies(),Tokenizer(),root,public,key,"dev")
        need(cp.score_set(rec)["strict"]==1,"Unusable pair.")
        rec[1]["score"]["strict"]=0
        need(cp.score_set(rec)["strict"]==0,"Half of a pair earned credit.")
        for f,wrong in [(key,key.read_bytes().splitlines()[0]+b"\n"), (hidden,hidden.read_bytes().replace(b"refuted",b"supported"))]:
            old=f.read_bytes()
            f.write_bytes(wrong)
            try:
                validate(root)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted damaged fixture.")
            f.write_bytes(old)
    return {"self_test":"passed","fictional":True,"model_used":False}


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    task=p.add_mutually_exclusive_group(required=True)
    task.add_argument("--self-test", action="store_true")
    task.add_argument("--check", type=Path, metavar="DEV_ROOT")
    task.add_argument("--example", type=Path, metavar="NEW_FOLDER")
    a=p.parse_args()
    if a.self_test:
        return self_test()
    if a.example:
        example(a.example)
    return validate(a.example or a.check)


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False,sort_keys=True))
