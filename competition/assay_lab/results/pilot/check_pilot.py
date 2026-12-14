"""Check the published aggregate pilot record. No model, network or credentials needed."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import json


def check(ok):
    if not ok:
        raise ValueError("unexpected pilot totals")


def totals(rows):
    out=Counter()
    for row in rows:
        check(set(row)=={'phase','model','records','input_tokens','output_tokens','usd'})
        for key in ('records','input_tokens','output_tokens'):
            value=row[key]
            check(type(value) is int and value>0)
            out[key]+=value
        price=Decimal(row['usd'])
        check(price.is_finite() and price>=0)
        out['usd']+=price
    return dict(out,usd=format(out['usd'],'f'))


def validate(record):
    rows=record['groups']
    check(record['service']=='OpenRouter' and record['release_score_input'] is False)
    check(len(rows)==len({(r['model'],r['phase']) for r in rows})==10)
    check(totals(rows)==record['total']==dict(records=1602,input_tokens=1911778,output_tokens=2501664,usd='1.12953519624'))
    expected={'qwen/qwen3.5-9b':639,'qwen/qwen3-vl-8b-instruct':601,'openai/gpt-oss-120b':362}
    for key,vals in [('model',expected),('phase',{'smoke':3,'programs':309,'grading':39,'pairs':1251})]:
        for k,n in vals.items():
            check(totals([r for r in rows if r[key]==k])['records']==n)
    t=record['program_test']
    check(t['attempts']==4*t['items']==120 and t['fully_correct_measurement_sets']==1)
    check([t[k] for k in ('crashes','api_failure','truncated_without_code','valid')]==[94,1,12,13])
    check(t['crashes']+t['api_failure']+t['truncated_without_code']+t['valid']==t['attempts'])
    p=record['explicit_control_test']
    check(p['pairs']==32 and p['primary_repeats']==4 and p['teacher_repeats']==2)
    check(p['primary_joint_rate']==p['teacher_joint_rate']==1.0)
    return record['total']


if __name__=='__main__':
    print(json.dumps(validate(json.loads(Path(__file__).with_name('usage.json').read_bytes())),sort_keys=True))
