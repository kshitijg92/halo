"""Re-score saved Assay Lab outputs using the original Growth environment.

Record-level joins exist only in memory. Public outputs contain counts and
transition tables. This module never produces model prompts or runs inference.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,sys


def need(ok,key):
    if not ok:
        raise ValueError(key)


def rows(path):
    with path.open('rb') as f:
        for raw in f:
            yield json.loads(raw)


def locate(code):
    sys.path.insert(0,str(code))
    from assay_eval.paths import check_envs,GROWTH_DIR
    check_envs()
    import growth
    need(Path(growth.__file__).resolve()==(GROWTH_DIR/'growth.py').resolve(),'environment')
    return growth


def growth_flags(g,public,hidden,record):
    episode=g.Episode(public,hidden)
    final=None
    visits=[]
    for turn in record['turns']:
        try:action=json.loads(turn['raw'])
        except ValueError:action=None
        observed=episode.step(action)
        need(observed==turn['observation'],'environment observations')
        if isinstance(observed,dict):
            visits.append(observed['ref']==hidden['target'])
        if isinstance(action,dict) and action.get('action')=='verdict':
            final=action
    need(episode.done and all(record[k]==v for k,v in episode.score().items()),'replayed outcome')
    target=hidden['target']
    seen={k:v for (row,k),v in episode.opened.items() if row==target}
    endpoint=episode.rows[target]['endpoint']
    proof=bool(final) and episode.proof_ok(final.get('evidence'))
    enough=g.decide(hidden['rule'],endpoint,seen)==hidden['verdict']
    correct=bool(episode.correct)
    strict=bool(episode.strict)
    need(strict==(correct and proof) and (not proof or enough),'strict implies verified verdict and evidence')
    need(len(visits)==len(episode.opened),'visit count')
    return dict(strict=strict,verdict=correct,cited=proof,available=enough,wrong_with_proof=proof and not correct,
                proof_gap=correct and not proof,wrong_row=any(not x for x in visits),
                opened=len(visits),off_target=visits.count(False),paid=episode.cost,invalid=episode.invalid,
                answered=final is not None,first_open_on_target=bool(visits and visits[0]),
                unresolved_answer=bool(final and final.get('verdict')=='unresolved'),
                label=hidden['verdict'],rule=hidden['rule'])


def growth_rows(g,data,split,layout,save,totals):
    env=g.AssayLabEnv('growth',data/'growth'/split/(layout+'.jsonl'))
    answer={}
    for row in rows(save/('growth_'+layout+'.jsonl')):
        key=row['case_id']
        need(key not in answer and key in env.cases,'growth id')
        answer[key]=growth_flags(g,*env.cases[key],row)
    need(answer.keys()==env.cases.keys() and len(answer)==totals['n'],'growth coverage')
    need(sum(r['strict'] for r in answer.values())==totals['strict'],'growth strict')
    need(sum(r['verdict'] for r in answer.values())==totals['verdict_accuracy'],'growth verdict')
    return answer


def imaging_rows(save,totals):
    members={}
    groups=defaultdict(list)
    for row in rows(save/'cellpainting_pairs.jsonl'):
        key=row['case_id']
        need(key not in members,'duplicate member')
        v=row['score']['verdict_accuracy']
        s=row['score']['strict']
        need(s in (0,1) and v in (0,1) and s<=v,'member')
        members[key]=dict(strict=bool(s),verdict=bool(v))
        groups[tuple(row['unit'])].append(key)
    need(all(len(v)==2 for v in groups.values()),'pair membership')
    pairs={tuple(sorted(pair)):{k:all(members[j][k] for j in pair) for k in ('strict','verdict')}
           for pair in groups.values()}
    need(len(pairs)==totals['n'] and len(members)==totals['members'],'pair counts')
    need(sum(item['strict'] for item in pairs.values())==totals['strict'],'pair total')
    need(sum(item['strict'] for item in members.values())==totals['member_strict'],'member total')
    need(sum(item['verdict'] for item in members.values())==totals['member_verdict_accuracy'],'member verdict')
    return members,pairs


def read_arm(code,data,save,split,seed):
    result=json.loads((save/'result.json').read_bytes())
    need(result['seed']==seed and result['split']==split and result['partial'] is False,'complete scorer')
    g=locate(code)
    out={k:growth_rows(g,data,split,k,save,result['families']['growth'][k]) for k in ('challenge','regular')}
    out['members'],out['pairs']=imaging_rows(save,result['families']['cellpainting']['pairs'])
    return out


def tally(records):
    fields=[k for k,v in next(iter(records.values())).items() if type(v) in (int,bool)]
    return dict(n=len(records),**{k:sum(row[k] for row in records.values()) for k in fields})


def transitions(left,right):
    need(left.keys()==right.keys() and len(left)>0,'matched units')
    def cell(a):
        return int(a['verdict'])+int(a['strict'])
    three=[[0]*3 for _ in range(3)]
    tables={field:dict(both=0,left_only=0,right_only=0,neither=0)
            for field,v in next(iter(left.values())).items() if type(v) is bool}
    for key,a in left.items():
        b=right[key]
        need(a.get('rule')==b.get('rule') and a.get('label')==b.get('label'),'targets')
        three[cell(a)][cell(b)]+=1
        for field,t in tables.items():
            k=('both' if b[field] else 'left_only') if a[field] else ('right_only' if b[field] else 'neither')
            t[k]+=1
    L=tally(left);R=tally(right)
    need(sum(three[2])==L['strict'] and sum(row[2] for row in three)==R['strict'],'joint support')
    return dict(n=len(left),state_transition=three,binary=tables)


def compare(arms):
    order=list(arms)
    need(len(order) in (2,3),'arm count')
    out={'arms':{},'matched':{},'layout':{},'subgroups':{}}
    for i,name in enumerate(order):
        current=arms[name]
        out['arms'][name]={k:tally(d) for k,d in current.items()}
        out['layout'][name]=transitions(current['regular'],current['challenge'])
        growth=current['challenge']
        out['subgroups'][name]={field:{value:tally({i:r for i,r in growth.items() if r[field]==value})
                                      for value in sorted(set(r[field] for r in growth.values()))}
                                for field in ('rule','label')}
        for prev in order[:i]:
            out['matched'][prev+'_to_'+name]={k:transitions(arms[prev][k],d) for k,d in current.items()}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('code','data','base','tuned'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prior',type=Path)
    p.add_argument('--split',choices=('dev','final'),required=True)
    p.add_argument('--seed',type=int,choices=(1,2,3),required=True)
    args=p.parse_args()
    arms={'base':args.base}
    if args.prior:arms['prior']=args.prior
    arms['tuned']=args.tuned
    print(json.dumps(compare({k:read_arm(args.code.resolve(),args.data,p,args.split,args.seed) for k,p in arms.items()}),
                     sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
