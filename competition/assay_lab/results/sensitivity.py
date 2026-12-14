"""Two post-hoc checks on the same reference labels and the six recorded confusion tables."""
import sys
import json
from fractions import Fraction as F
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from check_release import check_record,require


def f(tp, fp, fn):
    return F(2*tp, 2*tp+fp+fn)


def extremes(base, tuned, x):
    """x labels changing from included to excluded. Hold replies fixed across the relabeling."""
    b, t = base, tuned
    require(0 <= x <= b['fp']-b['invalid'] and
            x <= t['n']-t['tp']-t['fp']-t['fn'], 'bound outside checked support')
    upper_base = f(b['tp']+x,b['fp']-x,b['fn'])
    lower_tuned = f(t['tp'],t['fp'],t['fn']+x)
    return upper_base,lower_tuned


def selftest():
    """Enumerate hypothetical class assignments including replies that always count as wrong."""
    tested=0
    for available in range(1,5):
        for kinds in product(('flag','pass','invalid'),repeat=available):
            # One known true positive and one known false negative stay fixed.
            row=dict(tp=1,fp=available-kinds.count('pass'),fn=1,
                     invalid=kinds.count('invalid'),n=2+available)
            for x in range(min(kinds.count('flag'),kinds.count('pass'))+1):
                upper,lower=extremes(row,row,x)
                got=[]
                for flips in product((0,1),repeat=available):
                    if sum(flips)!=x:continue
                    tp,fp,fn=1,0,1
                    for kind,flip in zip(kinds,flips):
                        if flip:
                            tp+=kind=='flag'
                            fn+=kind!='flag'
                        else:
                            fp+=kind!='pass'
                    got.append(f(tp,fp,fn))
                require((min(got),max(got))==(lower,upper),'label bound test')
                tested+=1
    return tested


def compute(source,compare):
    require(source['track']=='ft-nemotron','Methods comparison only')
    stats=check_record(source)
    runs=source['runs']
    pairs=list(zip(runs[::2],runs[1::2]))
    q=[dict(seed=b['seed'],**compare(b,t)) for b,t in pairs]
    def total(k,sub=None):
        ranges=[r[k][sub] if sub else r[k] for r in q]
        return [sum(group) for group in zip(*ranges)]
    labels=[]
    for j in range(4):
        v=[extremes(b,t,j) for b,t in pairs]
        base,tuned=[sum(seq)/3 for seq in zip(*v)]
        labels.append({'additional_exclusions':j,'base_upper':str(base),'tuned_lower':str(tuned),
                       'mean_change_lower':str(tuned-base),'points_rounded':round(100*float(tuned-base),5)})
    require(labels[0]['base_upper']==stats['mean']['baseline_fraction'] and
            labels[0]['tuned_lower']==stats['mean']['value_fraction'],'original change')
    return {'queue_by_seed':q,'reviews_base':total('base','reviews'),'reviews_trained':total('tuned','reviews'),
            'fewer_reviews':total('fewer'),'exclusions_outside_base':total('base','misses'),
            'exclusions_outside_trained':total('tuned','misses'),
            'additional_exclusions':labels,'label_bound_unit_checks':selftest()}


def main():
    from selection.queue_bounds import compare
    report=compute(json.loads((ROOT/'counts.json').read_bytes()),compare)
    require(report==json.loads((ROOT/'sensitivity.json').read_bytes()),'saved sensitivity differs')
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
