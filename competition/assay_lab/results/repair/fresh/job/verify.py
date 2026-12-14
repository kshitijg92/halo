"""Validate paired delivery results. Standard library only. Reports aggregates, never replies."""
from pathlib import Path
import argparse,hashlib,itertools,json,math,re
CAPS={"arc_on":8192,"arc_off":48,"follow_on":2048,"follow_off":128,"gsm8k_on":4096,"gsm8k_off":768}
FOLLOW=dict(all=64,reverse=8,copy=8,replace=8,delimit=8,transpose=8,select=8,redact=8,case=8)
GROUPS={"arc_on":dict(all=80,prefix_128=80,prefix_512=80,prefix_2048=80,sensitivity=79),
        "arc_off":dict(all=80,sensitivity=79),"follow_on":FOLLOW,"follow_off":FOLLOW,
        "gsm8k_on":dict(all=32),"gsm8k_off":dict(all=32)}
ARMS=["base","V3C","V3D"]
PRIOR={"adapter_model.safetensors":"21c9fabb349b04994bb063b503a9ed8ecc5b88bf8bccdd84ef088e9e053ae0f4",
       "adapter_config.json":"f219d665c492e04bdeddbf223ddf3fb693acebd77e632c83c7acf6d7cc49100c"}
PIVOT={"both","base_only","tuned_only","neither"}
COLUMNS=set("n correct strict new_tokens at_cap absent closed unclosed malformed unclosed_at_cap unclosed_at_eos "
            "nonempty empty nonempty_correct empty_correct absent_correct normal_correct".split())


def need(v,reason):
    if not v:raise ValueError(reason)


def count(x):
    return type(x) is int and x>=0


def valid_time(x):
    return type(x) in (int,float) and math.isfinite(x) and x>=0


def check_group(task,g,row):
    n=GROUPS[task][g]
    fields=COLUMNS if task.startswith("follow") else COLUMNS|{"legacy_correct","credit_in_unclosed","parsed"}
    need(set(row)==fields and row["n"]==n and all(count(v) for v in row.values()),"group fields")
    need(all(v<=n for k,v in row.items() if k!="new_tokens"),"counts")
    cap=int(g.split("_")[1]) if g.startswith("prefix_") else CAPS[task]
    need(n<=row["new_tokens"]<=n*cap and row["new_tokens"]>=row["at_cap"]*cap,"token total")
    need(sum(row[k] for k in ("absent","closed","unclosed","malformed"))==n,"tag coverage")
    need(row["unclosed_at_cap"]+row["unclosed_at_eos"]==row["unclosed"] and
         row["unclosed_at_cap"]<=row["at_cap"] and row["unclosed_at_eos"]<=n-row["at_cap"],"stop reasons")
    need(row["nonempty"]+row["empty"]==row["closed"],"closed counts")
    need(sum(row[k+"_correct"] for k in ("empty","nonempty","absent"))==row["correct"] and
         all(row[k+"_correct"]<=row[k] for k in ("empty","nonempty","absent")),"correct within condition")
    need(row["normal_correct"]<=row["correct"] and row["normal_correct"]<=n-row["at_cap"]
         and row["correct"]-row["normal_correct"]<=row["at_cap"],"normal endings")
    if task.startswith("follow"):
        need(row["normal_correct"]==row["strict"]==row["correct"],"exact")
    else:
        need(row["credit_in_unclosed"]<=row["unclosed"] and
             row["correct"]+row["credit_in_unclosed"]<=row["legacy_correct"]<=row["correct"]+row["unclosed"]+row["malformed"],"credit")
        need(row["correct"]<=row["parsed"] and row["strict"]<=row["parsed"],"readable")


def add_up(groups,keys):
    for field,val in groups["all"].items():
        if field in keys:need(sum(row[field] for g,row in groups.items() if g!="all")==val,"groups do not add")


def verify(report,manifest_digest,adapter,config):
    need(set(report)==set("protocol prior complete manifest_sha256 model_revision adapter_sha256 config_sha256 "
        "input_checks batch seed budget_seconds caps prefixes arms paired versions loads seconds".split()),"report fields")
    need(report["protocol"]=="delivery-transfer-1" and report["complete"] is True and report["prior"]==PRIOR,"completion")
    need(report["manifest_sha256"]==manifest_digest and report["adapter_sha256"]==adapter and report["config_sha256"]==config,"pins")
    need(all(re.fullmatch("[a-f0-9]{64}",x) for x in (manifest_digest,adapter,config)),"digest")
    need(report["model_revision"]=="b968826d9c46dd6066d109eabc6255188de91218","base")
    need(report["caps"]==CAPS and report["prefixes"]==[128,512,2048] and report["seed"]==20261213
         and report["batch"]==32 and 60<=report["budget_seconds"]<=3300,"settings")
    need(set(report["arms"])==set(report["loads"])==set(ARMS) and
         all(valid_time(v) for v in report["loads"].values()) and valid_time(report["seconds"]),"arms")
    need(set(report["input_checks"])==set(CAPS),"tasks")
    for task,stats in report["input_checks"].items():
        need(set(stats)=={"n","max_prompt","token_ids_sha256","prompts_sha256"} and
             stats["n"]==GROUPS[task]["all"] and 0<stats["max_prompt"]<32768-CAPS[task],"inputs")
        need(all(re.fullmatch("[a-f0-9]{64}",stats[k]) for k in ("token_ids_sha256","prompts_sha256")),"hash")
    for arm,stages in report["arms"].items():
        need(set(stages)==set(CAPS),"missing task")
        for t,m in stages.items():
            need(set(m)=={"groups","seconds"} and valid_time(m["seconds"]) and set(m["groups"])==set(GROUPS[t]),"stage fields")
            for g,r in m["groups"].items():check_group(t,g,r)
            if t.startswith("follow"):add_up(m["groups"],COLUMNS)
            if t.startswith("arc"):
                allrows=m["groups"]["all"]
                for k,v in m["groups"]["sensitivity"].items():
                    need(0<=allrows[k]-v<=(CAPS[t] if k=="new_tokens" else 1),"sensitivity")
    edges={a+"_to_"+b:(a,b) for a,b in itertools.combinations(ARMS,2)}
    need(set(edges)==set(report["paired"]),"comparisons")
    for edge,stages in report["paired"].items():
        need(set(stages)==set(CAPS),"paired coverage")
        a,b=edges[edge]
        for t,groups in stages.items():
            need(set(groups)==set(GROUPS[t]),"pair groups")
            for g,metrics in groups.items():
                left,right=(report["arms"][k][t]["groups"][g] for k in (a,b))
                n=left["n"]
                need(set(metrics)==set(left)-{"n","new_tokens"},"comparisons")
                for k,table in metrics.items():
                    need(set(table)==PIVOT|{"n","delta_points"} and table["n"]==n,"cell keys")
                    need(all(count(table[x]) for x in PIVOT) and sum(table[x] for x in PIVOT)==n,"cell counts")
                    need(table["both"]+table["base_only"]==left[k] and
                         table["both"]+table["tuned_only"]==right[k] and
                         table["delta_points"]==round(100*(right[k]-left[k])/n,4),"margins")
                    if t.startswith("arc") and g=="sensitivity":
                        need(all(0<=groups["all"][k][x]-table[x]<=1 for x in PIVOT),"paired sensitivity")
            if t.startswith("follow"):
                for k in groups["all"]:
                    for x in PIVOT:
                        need(groups["all"][k][x]==sum(v[k][x] for g,v in groups.items() if g!="all"),"paired fields")
    # Three binary measurements must admit a common 2 by 2 by 2 table.
    for task,groups in GROUPS.items():
        for group,n in groups.items():
            for k in report["paired"]["base_to_V3D"][task][group]:
                a,b,c=(report["arms"][name][task]["groups"][group][k] for name in ARMS)
                ab,ac,bc=(report["paired"][e][task][group][k]["both"] for e in edges)
                need(max(0,ab+ac-a,ab+bc-b,ac+bc-c)<=min(ab,ac,bc,n-a-b-c+ab+ac+bc),"joint feasibility")
    return True


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("report",type=Path)
    ap.add_argument("--adapter-sha",required=True)
    ap.add_argument("--config-sha",required=True)
    a=ap.parse_args()
    r=json.loads(a.report.read_bytes())
    verify(r,hashlib.sha256(Path(__file__).with_name("manifest.json").read_bytes()).hexdigest(),a.adapter_sha,a.config_sha)
    for t in CAPS:
        print(t,[(k,r["arms"][k][t]["groups"]["all"]["correct"]) for k in ARMS])
