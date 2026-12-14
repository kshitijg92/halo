"""What can be said about cases with a parseable answer from both models?

Enumerate the free counts in the intersection where both answers were parsed.
This conditions on a model-dependent event. It is a description of that subset
and does not identify accuracy if every answer had been readable.
"""
from pathlib import Path
from itertools import product, combinations_with_replacement
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_stats import table, require, origin, FIELDS


def bounds(z):
    cc, left, right, neither = table(z["correct"])
    pp, first, second, none = table(z["parsed"])
    require(cc+left+right+neither == pp+first+second+none, "denominators")
    possibilities = []
    for i in range(left+1):
        for j in range(right+1):
            # i and j are correct only for the first or second model,
            # respectively, when both answers can be parsed.
            wrong = pp - cc - i - j
            first_only = first - (left-i)
            second_only = second - (right-j)
            if min(wrong,first_only,second_only) < 0:
                continue
            require(wrong+first_only+second_only+none==neither,"non-credit margin")
            possibilities.append([cc+i,cc+j,j-i,i,j,left-i,right-j])
    require(possibilities,"no feasible transition table")
    fields=("left_correct","right_correct","net_inside","lost_within","gained_within",
            "lost_to_unparsed","gained_from_unparsed")
    out={k:[min(x),max(x)] for k,x in zip(fields,zip(*possibilities))}
    out.update(both_parsed=pp,left_only_parsed=first,right_only_parsed=second,neither_parsed=none,
               net_total=right-left,both_correct=cc,feasible_tables=len(possibilities))
    if "unclosed" in z:
        check=origin(z)
        require(check["from_state"]["parsed_wrong"]==out["gained_within"] and
                check["to_state"]["parsed_wrong"]==out["lost_within"] and
                check["from_state"]["unparsed"]==out["gained_from_unparsed"] and
                check["to_state"]["unparsed"]==out["lost_to_unparsed"],"independent cross-check")
    return out


def describe(fresh,repeat):
    result={"repeat":{},"fresh":{}}
    for task in ("arc_on","arc_off","mmlu","gsm8k"):
        result["repeat"][task]=bounds(repeat["paired"][task]["all"])
    for pair,items in fresh["paired"].items():
        target=result["fresh"][pair]={}
        for task in ("arc_on","arc_off","gsm8k_on","gsm8k_off"):
            for group in (("all","sensitivity") if task.startswith("arc") else ("all",)):
                target[task+"_"+group]=bounds(items[task][group])
    return result


def self_test():
    # 0 unparsed, 1 wrong, 2 correct. Check all nine-cell tables of sizes 1 to 6.
    total=0
    for n in range(1,7):
        possible={}
        for seq in combinations_with_replacement(list(product(range(3),repeat=2)),n):
            def tab(q):
                pairs=[(a>=q,b>=q) for a,b in seq]
                return tuple(pairs.count(x) for x in ((True,True),(True,False),(False,True),(False,False)))
            inside=[(a,b) for a,b in seq if a and b]
            u=sum(a==2 for a,b in inside)
            v=sum(b==2 for a,b in inside)
            possible.setdefault((tab(2),tab(1)),set()).add((u,v,v-u))
            total+=1
        for key,truth in possible.items():
            stats=bounds({k:dict(n=n,**dict(zip(FIELDS,t))) for k,t in zip(("correct","parsed"),key)})
            for name,values in zip(("left_correct","right_correct","net_inside"),zip(*truth)):
                require(stats[name]==[min(values),max(values)],"attainable endpoints")
            require(stats["feasible_tables"]==len(truth),"distinct tables")
    return total


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.test:
        print(self_test(),"synthetic contingency tables checked")
    if args.verify or not args.test:
        directory=Path(__file__).resolve().parent
        current=describe(*(json.loads((directory/d/"scores.json").read_bytes()) for d in ("fresh","repeat")))
        if args.verify:
            require(current==json.loads((directory/"shared_answers.json").read_bytes()),"report changed")
            print("Common readable subsets verified")
        else:
            print(json.dumps(current,indent=2,sort_keys=True,allow_nan=False))
