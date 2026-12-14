"""Counterfactual review workload from aggregate confusion counts. No model, access to replies or packages needed."""
from itertools import product
from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
def check(v):
    if not v:raise ValueError('unexpected queue arithmetic')
def bounds(r):
    n,tp,fp,fn,u=[r[k]for k in ('n','tp','fp','fn','invalid')]
    check(all(type(x)is int and x>=0 for x in (n,tp,fp,fn,u))and tp+fp+fn<=n and u<=fp+fn)
    # An unreadable answer on an eligible record already counts as an FP.
    # If the true class is exclusion it counts as an FN instead.
    least=max(0,u-fp)
    most=min(u,fn)
    return dict(reviews=[tp+fp+least,tp+fp+most],misses=[fn-most,fn-least])
def compare(a,b):
    check(a['tp']+a['fn']==b['tp']+b['fn']==28 and a['n']==b['n']==163)
    x,y=bounds(a),bounds(b)
    return dict(base=x,tuned=y,fewer=[x['reviews'][0]-y['reviews'][1],x['reviews'][1]-y['reviews'][0]])
def brute():
    # Enumerate small truth-by-return tables directly. The three possible model replies
    # within each class are a flag, an unflagged answer, and an unreadable answer.
    from collections import defaultdict
    seen=defaultdict(set)
    for n in range(6):
        for u in product(range(6),repeat=n):
            a,b,c,d,e,f=[u.count(i)for i in range(6)]
            # exclusion class (a,b,c), eligible class (d,e,f)
            seen[n,a,d+f,b+c,c+f].add((a+c+d+f,b))
    for k,v in seen.items():
        x=bounds(dict(zip(('n','tp','fp','fn','invalid'),k)))
        check(v==set(zip(range(x['reviews'][0],x['reviews'][1]+1),range(x['misses'][1],x['misses'][0]-1,-1))))
    return len(seen)
def report():
    x=json.loads((P/'queue.json').read_text())
    check(set(x)=={'original','repeat'})
    out={}
    for k in ('original','repeat'):
        z=x[k];check([s['seed']for s in z]==[1,2,3])
        out[k]=[compare(s['base'],s['r3'])for s in z]
    f=json.loads((P/'facts.json').read_text())['earlier_offline']['P']
    out['direct']=[compare(f['base_on_direct'],f['r3_extract'])]
    return out
def validate():
    test=brute()
    r=report()
    for task,margins in [('original',[[8,13],[6,8],[4,8]]),('repeat',[[5,8],[9,12],[5,8]]),('direct',[[0,3]])]:
        check([x['fewer']for x in r[task]]==margins)
    print('Review ranges and potential misses verified, including',test,'small aggregate tables.')
    print(json.dumps(r,indent=2))
if __name__=='__main__':validate()
