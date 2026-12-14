"""Give perfect support to every already credited verdict. Aggregate arithmetic only."""
import itertools
import sys
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_release import check_record, fmt, require


def range_both(n, credited, strict_members, strict_pairs):
    """Bounds on pairs with two credited verdicts. Strict success implies verdict credit."""
    require(all(type(k) is int for k in (n, credited, strict_members, strict_pairs)), 'integer counts')
    require(n > 0 and 0 <= strict_pairs <= n and
            2 * strict_pairs <= strict_members <= n + strict_pairs and
            strict_members <= credited <= 2 * n, 'inconsistent pair counts')
    low = max(strict_pairs, credited - n)
    high = min(credited // 2, credited - (strict_members - strict_pairs))
    require(low <= high, 'empty interval')
    return [low, high]


def test_both():
    """Each member can lack verdict credit, have verdict credit only, or pass strictly."""
    checked = patterns = 0
    for n in range(1, 5):
        possible = {}
        for states in itertools.product((0, 1, 2), repeat=2*n):
            pairs = tuple(zip(states[::2], states[1::2]))
            key = (sum(v >= 1 for v in states), states.count(2),
                   sum(min(l, r) == 2 for l, r in pairs))
            possible.setdefault(key, set()).add(sum(min(l, r) >= 1 for l, r in pairs))
            patterns += 1
        for key, found in possible.items():
            lo, hi = range_both(n, *key)
            require(found == set(range(lo, hi + 1)), 'exhaustive disagreement')
            checked += 1
    return {'patterns': patterns, 'count_combinations': checked, 'max_pairs': 4}


def arm(row):
    p = row['pairs']
    g = row['challenge']
    v, s, a = p['member_verdict_accuracy'], p['member_strict'], p['strict']
    low, high = range_both(p['n'], v, s, a)
    observed = (Fraction(g['strict'], g['n']) + Fraction(a, p['n'])) / 2
    ceiling = (Fraction(g['verdict_accuracy'], g['n']) + Fraction(high, p['n'])) / 2
    require(observed <= ceiling, 'strict score above ceiling')
    return {'growth_credited_verdicts': g['verdict_accuracy'], 'growth_strict': g['strict'],
            'members_with_verdict_credit': v, 'strict_members': s, 'strict_pairs': a,
            'pairs_with_two_credited_verdicts': [low, high], 'observed_strict_fraction': str(observed),
            'ceiling_with_perfect_evidence_fraction': str(ceiling)}


def analyze(data):
    require(data['track'] == 'ft-hf', 'Assay Lab only')
    original = check_record(data)
    by_seed = []
    for i in (0, 2, 4):
        left, right = data['runs'][i:i+2]
        base, trained = arm(left), arm(right)
        ceiling = Fraction(base['ceiling_with_perfect_evidence_fraction'])
        observed = Fraction(trained['observed_strict_fraction'])
        by_seed.append({'seed': left['seed'], 'base': base, 'V3C': trained,
                        'base_ceiling_vs_observed': fmt(ceiling, observed)})
    def mean(k):
        return sum(Fraction(x['base_ceiling_vs_observed'][k]) for x in by_seed) / 3
    result = fmt(mean('baseline_fraction'), mean('value_fraction'))
    require(result['value_fraction'] == original['mean']['value_fraction'], 'observed score')
    return {'base_ceiling_vs_observed': result, 'by_seed': by_seed,
            'synthetic_check': test_both(), 'counts_only': True}


def main():
    result = analyze(json.loads((HERE / 'counts.json').read_bytes()))
    require(result == json.loads((HERE / 'proof_credit.json').read_bytes()), 'saved analysis differs')
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
