"""Pair the two generalization diagnostics without saving generated answers.
Expects the per-arm reports from run_probe.py. Python 3.11+ standard library.
"""
from pathlib import Path
from collections import defaultdict
import argparse, json, math, random, sys, hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE if (HERE/'fixture.py').is_file() else HERE/'probe'))
from fixture import need,table_cases,table_script
SETS=['arc','mmlu','gsm8k','instruction','tool','table']

def bootstrap(w,l,n):
    # Sample n paired contributions with replacement. Other entries have delta zero.
    def one(rng):
        s=0
        for _ in range(n):
            i=rng.randrange(n)
            s+=(i<w)-(w<=i<w+l)
        return s
    rng=random.Random(20261213)
    v=sorted(one(rng) for _ in range(20000))
    return [round(100*v[i]/n,4)for i in (499,19499)]

def paired(x,y,boot=False):
    n=len(x)
    need(0<n==len(y))
    table=[0,0,0,0]
    for i,j in zip(x,y):table[int(i)*2+int(j)]+=1
    neither,gain,loss,both=table
    d=dict(n=n,base=loss+both,r3=gain+both,gain=gain,loss=loss,both=both,neither=neither,
           delta_pp=round(100*(gain-loss)/n,4))
    if boot:d['paired_95_pp']=bootstrap(gain,loss,n)
    return d

def vector(report,k):
    x=report['success_bits'][k]
    r=report['summary'][k]
    need(set(x)<=set('01') and len(x)==r['n']==(288 if k=='table' else 96))
    need(len(x)>=r['parsed']>=x.count('1')==r['correct']>=r['strict']>=0)
    need(r['unclosed']+r['parsed']<=r['n'])
    return tuple(int(y) for y in x)

def groups(rows,x,cols):
    by=defaultdict(list)
    for r,v in zip(rows,x,strict=True):by[tuple(r[key]for key in cols)].append(v)
    return [int(all(by[k])) for k in sorted(by)]

def answer_switches(rows,x):
    # Every parsed answer is binary, so a change of correctness on a fixed key identifies a flip.
    by=defaultdict(dict)
    for r,v in zip(rows,x,strict=True):
        k=(r['block'],r['switch'],r['target'])
        by[k][r['condition']]=v
    need(len(by)==96)
    return dict(n=96,aligned_but_not_opposed=sum(o['aligned'] and not o['opposed'] for o in by.values()),
        opposed_but_not_aligned=sum(o['opposed'] and not o['aligned'] for o in by.values()))

def analyze(base,tune):
    need(base['complete'] and tune['complete'] and base['protocol']==tune['protocol']==1)
    need(base['versions']==tune['versions'])
    rows=table_cases()
    need(all(table_script(r['prompt'])==r['gold'] for r in rows))
    out=dict(versions=base['versions'],modes={})
    for mode in ('off','on'):
        a,b=base['reports'][mode],tune['reports'][mode]
        need(a['inputs']==b['inputs'])
        need(sorted(a['summary'])==sorted(b['summary'])==sorted(SETS))
        section=dict(input_order_sha256=a['inputs'],overall={},diagnostics={'base':a['summary'],'r3':b['summary']})
        for k in SETS:
            s,t=vector(a,k),vector(b,k)
            section['overall'][k]=paired(s,t,k in ('arc','mmlu','gsm8k'))
        st=[vector(x,'table')for x in (a,b)]
        foot={'all_twelve':paired(*(groups(rows,x,['block']) for x in st)),
              'both_assignments':paired(*(groups(rows,x,['block','target','hint']) for x in st))}
        def pair_subset(idx):return paired(*([x[i] for i in idx] for x in st))
        for label in ('blank','aligned','opposed'):
            foot[label]=pair_subset([i for i,r in enumerate(rows)if r['condition']==label])
        for match,label in [(0,'different_values'),(1,'same_value')]:
            foot[label]=pair_subset([i for i,r in enumerate(rows)if r['block']%2==match])
        for who,rep,x in [('base',a,st[0]),('r3',b,st[1])]:
            r=answer_switches(rows,x)
            r['all_parsed']=rep['summary']['table']['parsed']==288
            r['min_answer_changes']=max(0,r['aligned_but_not_opposed']+r['opposed_but_not_aligned']-(288-rep['summary']['table']['parsed']))
            foot[who+'_tag_sensitivity']=r
        section['table']=foot
        out['modes'][mode]=section
    return out

def check(x):
    for m in ('off','on'):
        a=x['modes'][m]
        for k,p in a['overall'].items():
            need(p['base']==a['diagnostics']['base'][k]['correct'])
            need(p['r3']==a['diagnostics']['r3'][k]['correct'])
            if 'paired_95_pp'in p:need(bootstrap(p['gain'],p['loss'],p['n'])==p['paired_95_pp'])
        for k,p in list(a['overall'].items())+list(a['table'].items()):
            if 'gain' not in p:continue
            need(p['both']+p['neither']+p['gain']+p['loss']==p['n'])
            need(p['base']==p['loss']+p['both'] and p['r3']==p['gain']+p['both'])
            need(p['delta_pp']==round(100*(p['gain']-p['loss'])/p['n'],4))
        sub=a['table']
        for k in ('base','r3','gain','loss','both','neither','n'):
            total=a['overall']['table'][k]
            need(total==sum(sub[l][k] for l in ('blank','aligned','opposed')))
            need(total==sub['different_values'][k]+sub['same_value'][k])
        need(sub['all_twelve']['n']==24 and sub['both_assignments']['n']==144)
        for key in ('base','r3'):
            need(sub['all_twelve'][key]*6<=sub['both_assignments'][key]<=a['overall']['table'][key]//2)
            need(sub['both_assignments'][key]>=a['overall']['table'][key]-144)
            switches=sub[key+'_tag_sensitivity']
            need(sub['aligned'][key]-sub['opposed'][key]==switches['aligned_but_not_opposed']-switches['opposed_but_not_aligned'])
    return True
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path);ap.add_argument('--r3',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--verify',type=Path)
    a=ap.parse_args()
    if a.verify:
        check(json.loads(a.verify.read_bytes()))
        print('Aggregate invariants and all bootstrap endpoints verified.')
        return
    need(a.base and a.r3 and a.out)
    data=analyze(json.loads(a.base.read_bytes()),json.loads(a.r3.read_bytes()))
    check(data)
    with a.out.open('x') as f:json.dump(data,f,indent=2,sort_keys=True);f.write('\n')
if __name__=='__main__':main()
