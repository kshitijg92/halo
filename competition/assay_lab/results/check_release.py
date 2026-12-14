"""Recompute a paired Halo release result from aggregate counts. Only the standard library is required."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import re


def require(value, what):
    if not value:
        raise ValueError(what)


def count(x, n, label):
    require(type(x) is int and 0 <= x <= n, label)
    return x


def seconds(x):
    require(type(x) in (float, int) and math.isfinite(x) and x >= 0, "timing")


def rounded(value, target, precision=4):
    require(type(value) in (int, float) and math.isfinite(value) and
            abs(value - float(target)) <= (0.5 * 10**(-precision) + 1e-12) and
            round(value, precision) == value, 'printed rate')


def conservative(q, baseline=False, places=6):
    k = 10**places
    return (math.ceil(q*k) if baseline else math.floor(q*k)) / k


def fmt(p, q):
    return {"baseline": conservative(p, True), "value": conservative(q),
            "baseline_fraction": str(p), "value_fraction": str(q), "difference_pp": round(float(q-p)*100, 5)}


def intersection(a, b, n):
    """Possible counts in A and B, given only their sizes within the same n records."""
    count(a, n, 'first marginal')
    count(b, n, 'second marginal')
    return [max(0, a+b-n), min(a, b)]


def mf(r):
    score = method_counts(r)
    seconds(r['duration'])
    require(r['duration'] >= r['elapsed_s']-0.15, 'inconsistent timer')
    return score


def method_counts(r):
    require((r['n'],r['n_papers'],r['n_out_of_scope']) == (163,95,28), "incomplete Methods cohort")
    tp = count(r['tp'], 28, 'tp')
    fp = count(r['fp'], 135, 'fp')
    fn = count(r['fn'], 28, 'fn')
    require(tp+fn == 28, 'exclusion count')
    count(r['invalid'], fp+fn, 'invalid scored as wrong')
    count(r['retries'], 163, 'retry count')
    require(r['invalid'] <= r['retries'], 'retry rule')
    score = F(2*tp, 2*tp+fp+fn)
    rounded(r['f1'], score)
    rounded(r['precision'], F(tp, tp+fp))
    rounded(r['recall'], F(tp, 28))
    rounded(r['accuracy'], F(163-fp-fn, 163))
    seconds(r['elapsed_s'])
    count(r['n_with_tokens'], 163, 'token reporting')
    if r['n_with_tokens']:
        require(type(r['mean_new_tokens']) in (float,int) and 0 <= r['mean_new_tokens'] <= 16384,
                'completion length')
    return score


def qf(r):
    seconds(r['load_seconds'])
    seconds(r['wall_seconds'])
    for family in ('challenge','regular','pairs'):
        c = r[family]
        n = 192 if family == 'pairs' else 67
        require(c['n'] == n, 'incomplete layout')
        seconds(c['seconds'])
        a = count(c['strict'], n, 'strict')
        rounded(c['rate'], F(a, n))
        if family == 'pairs':
            require(c['members'] == 384, 'pair denominator')
            b = count(c['member_strict'], 384, 'strict members')
            require(2*a <= b <= n+a, 'pair and member counts')
            require(b <= count(c['member_verdict_accuracy'], 384, 'verdict count'), 'strict subset')
        else:
            require(a <= count(c['verdict_accuracy'], 67, 'verdict count'), 'strict subset')
            require(type(c['invalid_action_rate']) in (int,float) and
                    0 <= c['invalid_action_rate'] <= 1, 'invalid action rate')
    score = (F(r['challenge']['strict'],67) + F(r['pairs']['strict'],192))/2
    rounded(r['primary'], (r['challenge']['rate']+r['pairs']['rate'])/2)
    return score


def unreadable_tests(base, tuned):
    """Two *separate* post-hoc bounds. Every unreadable first answer gets one retry.
    Invalid replies score as errors on their reference class. No joins across arms.
    """
    def rate(tp, fp, fn):
        return F(2*tp, 2*tp+fp+fn)
    y, p, m, i = (base[k] for k in ('tp', 'fp', 'fn', 'invalid'))
    # Correct every invalid base answer. The unknown class split must fit the errors.
    fixed = max(rate(y+d, p-(i-d), m-d) for d in range(max(0, i-p), min(i,m)+1))
    y, p, m, i = (tuned[k] for k in ('tp', 'fp', 'fn', 'invalid'))
    tn = tuned['n']-y-p-m
    # At most retries minus invalid replies can have rescued a correct answer.
    # Every lost correct reply becomes an error under the original invalid rule.
    lost = min(tuned['retries']-i, y+tn)
    first = min(rate(y-d, p+(lost-d), m+d) for d in range(max(0, lost-tn), min(y,lost)+1))
    return {'base_with_invalid_fixed_max_f1': str(fixed),
            'tuned_first_attempt_min_f1': str(first),
            'tuned_first_attempt_min_correct': y+tn-lost,
            'tuned_possible_retry_gains_cap': lost}


def stress_means(by_seed, base, tuned):
    trial = [s['details']['format_checks'] for s in by_seed]
    def avg(key):
        return sum(F(item[key]) for item in trial)/len(trial)
    fixed = avg('base_with_invalid_fixed_max_f1')
    first = avg('tuned_first_attempt_min_f1')
    return {'correct_all_base_invalid': fmt(fixed, tuned),
            'discard_tuned_retries': fmt(base, first),
            'tuned_first_attempt_min_correct': sum(row['tuned_first_attempt_min_correct'] for row in trial),
            'tuned_possible_retry_gains_cap': sum(row['tuned_possible_retry_gains_cap'] for row in trial)}


def m_detail(b, t):
    return {
        'format_checks': unreadable_tests(b,t),
        'net_fewer_false_alarms': b['fp']-t['fp'],
        'net_fewer_misses': b['fn']-t['fn'],
        'net_fewer_invalid': b['invalid']-t['invalid'],
        'fewer_errors_lower_bound_among_readable_pairs': (b['fp']+b['fn']-t['fp']-t['fn'])-b['invalid'],
        'false_alarms_fixed_bounds': intersection(b['fp'],135-t['fp'],135),
        'new_false_alarms_bounds': intersection(135-b['fp'],t['fp'],135),
        'misses_fixed_bounds': intersection(b['fn'],t['tp'],28),
        'new_misses_bounds': intersection(b['tp'],t['fn'],28)
    }


def q_detail(b, t):
    result = {}
    for layout in ('challenge','regular','members'):
        if layout == 'members':
            n = 384
            a,z = b['pairs'],t['pairs']
            v,s = 'member_verdict_accuracy','member_strict'
        else:
            n = 67
            a,z = b[layout], t[layout]
            v,s = 'verdict_accuracy','strict'
        result[layout] = {
            'n':n, 'verdict_correct':[a[v],z[v]], 'strict':[a[s],z[s]],
            'correct_verdict_without_strict_credit':[a[v]-a[s],z[v]-z[s]],
            'net_more_correct_verdicts': z[v]-a[v],
            'net_more_strict':z[s]-a[s],
            'net_fewer_correct_but_nonstrict':(a[v]-a[s])-(z[v]-z[s]),
            'wrong_verdict_to_strict_bounds':intersection(n-a[v],z[s],n),
            'correct_but_nonstrict_to_strict_bounds':intersection(a[v]-a[s],z[s],n),
            'strict_to_nonstrict_bounds':intersection(a[s],n-z[s],n)
        }
    result['pairs'] = {'strict':[b['pairs']['strict'],t['pairs']['strict']],
            'nonstrict_to_strict_bounds':intersection(192-b['pairs']['strict'],t['pairs']['strict'],192),
            'strict_to_nonstrict_bounds':intersection(b['pairs']['strict'],192-t['pairs']['strict'],192)}
    return result


def token_ratio(rows):
    if any(r['n_with_tokens'] != 163 for r in rows):
        return None
    means, bounds = [],[]
    for arm in (rows[::2],rows[1::2]):
        mean = sum(F(str(r['mean_new_tokens'])) for r in arm)/3
        means.append(mean)
        bounds.append([mean-F(1,20),mean+F(1,20)+F(16384*sum(r['retries'] for r in arm),489)])
    if bounds[0][0] <= 0:
        return None
    return {'scored_means':[round(float(m),1) for m in means],
            'scored_reduction_pct':round(100*float(1-means[1]/means[0]),2),
            'reduction_bounds_pct_including_discarded_replies':[
                math.floor(1000*(1-bounds[1][1]/bounds[0][0]))/10,
                math.ceil(1000*(1-bounds[1][0]/bounds[0][1]))/10]}


def evaluate(data):
    t = data['track']
    require(t in ('ft-nemotron','ft-hf'), 'track')
    m = t == 'ft-nemotron'
    trained = 'r3' if m else 'V3C'
    rows = data['runs']
    require([(x['seed'],x['arm']) for x in rows] ==
            [(s, a) for s in (1,2,3) for a in ('base',trained)], 'seed or arm mismatch')
    require(all(type(x['seed']) is int for x in rows), 'seed type')
    rates = [(mf if m else qf)(x) for x in rows]
    base = sum(rates[::2])/3
    tuned = sum(rates[1::2])/3
    out = {'track':t, 'trained':trained, 'mean':fmt(base,tuned), 'by_seed':[]}
    for i in (0,2,4):
        b, a = rows[i:i+2]
        out['by_seed'].append({'seed':b['seed'], **fmt(rates[i], rates[i+1]),
                               'details': (m_detail if m else q_detail)(b,a)})
    if m:
        out.update(token_volume=token_ratio(rows), format_checks=stress_means(out['by_seed'],base,tuned))
    return out


def check_record(d):
    m = d['track'] == 'ft-nemotron'
    require(d['hardware'] == ('h200x2' if m else 'h200'), 'hardware')
    require(len(d['sources']) == 3 and set(d['sources'])=={'base','data','tuned'} and all(
        re.fullmatch('[0-9a-f]{40}',x) for x in d['sources'].values()), 'sources')
    if m:
        rc = d['recovery']
        require(rc['nc_expected'] == rc['nc_reproduced'] == 23 and rc['nc_excluded']==0 and
                rc['nc_papers']==18, 'recovery')
        require(d['evaluator_zip_sha256']=='7389890dc1c68955d6b9b7368980043d69a06dd99cf674d462506eb90d812482','scorer revision')
    else:
        require(len(d['data_files']) == 7 and all(re.fullmatch('[0-9a-f]{64}',h)
                for h in d['data_files'].values()), 'evaluation files')
        for k in ('adapter_sha','config_sha'):
            require(re.fullmatch('[0-9a-f]{64}',d[k]), 'model digest')
    return evaluate(d)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts',type=Path,default=Path(__file__).with_name('counts.json'))
    p.add_argument('--short',action='store_true')
    a=p.parse_args()
    data=json.loads(a.counts.read_bytes())
    result=check_record(data)
    if a.counts.name=='counts.json' and a.counts.with_name('analysis.json').exists():
        require(json.loads(a.counts.with_name('analysis.json').read_bytes()) == result, 'analysis mismatch')
    if a.short:
        result=result['mean']
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
