"""Unchanged counting functions from the local assessment. No network, replies or GPU."""
from fractions import Fraction
import re
MODES=("on","off")
def need(x,k):
    if not x: raise ValueError(k)

def compare_general(fresh,broad):
    rows={}
    holds=[]
    def compare(panel,task,group,label,cap=None):
        arms=panel['arms']
        def stats(name):return arms[name][task]['groups'][group]
        src,dst=stats('base'),stats('V3D')
        n=src['n']
        need(n==dst['n'] and n>0 and all(type(stats(a)['correct']) is int and 0<=stats(a)['correct']<=n for a in arms),'general counts')
        delta=dst['correct']-src['correct']
        record=dict(n=n,counts={a:stats(a)['correct'] for a in arms},delta_points=round(100*delta/n,4),
                    unclosed={a:stats(a)['unclosed'] for a in arms})
        if cap is not None:
            need(n==80,'ARC denominator')
            passed=delta>=-8 and (task!='arc_on' or dst['unclosed']<=4)
        else:passed=10*delta>=-n
        record['passed']=passed
        if not passed:holds.append(label)
        rows[label]=record
    for mode in MODES:
        compare(fresh,'arc_'+mode,'all','fresh_arc_'+mode,8)
        for k in ('gsm8k','follow'):compare(fresh,k+'_'+mode,'all','fresh_'+k+'_'+mode)
    for task in ('arc_off','arc_on','mmlu','gsm8k'):compare(broad,task,'all','repeat_'+task)
    for task,groups in [('bfcl',('ast','irrelevance')),('mock_json',('calls','direct')),('mock_native',('calls','direct'))]:
        for group in groups:compare(broad,task,group,'repeat_'+task+'_'+group)
    return rows,holds

def logic(x):
    names=['base','V3D']
    need(x['requested']==names and set(x['arms'])==set(names) and set(x['paired'])=={'synthetic'},'challenge arms')
    table={}
    for name in names:
        a=x['arms'][name]
        need(a['complete'] is True and set(a['stages'])=={'synthetic'},'original challenge only')
        row=a['stages']['synthetic']['aggregate']
        table[name]=row
        by=row['pairs_by_rule']
        need(set(by)=={'both','either'} and all(v['n']==24 for v in by.values()),'rule counts')
        for k,v in row['pairs'].items():
            need(v==sum(r[k] for r in by.values()) and all(type(t[k])==int and 0<=t[k]<=24 for t in by.values()),'rule subtotal '+k)
        for which,n,keys in [('cases',96,('correct','strict','proof_open','proof_cited')),
                             ('pairs',48,('both_correct','both_strict','both_evidence','both_unresolved'))]:
            need(row[which]['n']==n,'challenge totals')
            for k in keys:
                p=x['paired']['synthetic'][which][k]
                need(p['n']==n and sum(p[f] for f in ('wins','losses','both','neither'))==n
                     and all(type(p[f])==int and p[f]>=0 for f in ('wins','losses','both','neither')),'challenge matched '+k)
                need(row[which][k]==p['both']+p['losses' if name=='base' else 'wins'],'challenge margin '+k)
    return {name:{k:v for k,v in row.items() if k in ('cases','pairs','pairs_by_rule')} for name,row in table.items()}

def official(r,dev):
    seeds=[1] if dev else [1,2,3]
    names=['base','V3C','V3D'] if dev else ['base','V3D']
    layout={'challenge':56,'regular':56,'pairs':160,'paraphrase':56,'paraphrase_units':453} if dev else {'challenge':67,'regular':67,'pairs':192}
    need([(t['seed'],t['arm']) for t in r['runs']]==[(s,a) for s in seeds for a in names],'pairing')
    need(r['split']==('dev' if dev else 'final') and len(r['data_files'])==(11 if dev else 7) and
         all(re.fullmatch('[a-f0-9]{64}',v) for v in r['data_files'].values()),'split and files')
    metrics=[]
    for t in r['runs']:
        for key,n in layout.items():
            v=t[key]
            need(v['n']==n and type(v['strict'])==int and 0<=v['strict']<=n and v['rate']==round(v['strict']/n,4),'strict '+key)
            if key in ('pairs','paraphrase_units'):
                need(v['members']==2*n and v['strict']*2<=v['member_strict']<=v['member_verdict_accuracy']<=2*n,'members')
            else:need(v['strict']<=v['verdict_accuracy']<=n,'verdict')
        exact=sum(Fraction(t[key]['strict'],layout[key]) for key in ('challenge','pairs'))/2
        need(round((t['challenge']['rate']+t['pairs']['rate'])/2,4)==t['primary'],'recorded score')
        metrics.append(dict(seed=t['seed'],arm=t['arm'],primary=t['primary'],exact=float(exact),
               strict={k:t[k]['strict'] for k in layout}))
        s=r['aggregate_cases'].get(str(t['seed']))
        if s:
            aa=s['arms'][t['arm']]
            for k in ('regular','challenge','pairs'):
                need(aa[k]['n']==layout[k] and aa[k]['strict']==t[k]['strict'],'independent strict')
                if k!='pairs':need(aa[k]['verdict']==t[k]['verdict_accuracy'],'independent verdict')
            need(aa['members']['verdict']==t['pairs']['member_verdict_accuracy'] and aa['members']['strict']==t['pairs']['member_strict'],'member margins')
    return dict(scores=metrics,layout=layout,paired_seeds=sorted(r['aggregate_cases']),secondary_exceptions=r.get('analysis_failures',[]))

