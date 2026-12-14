"""Compute a new six-run mean from official aggregate result.json files, using unrounded counts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import check_release as metrics


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError('duplicate field')
    return dict(items)


def read_json(f):
    if not f.is_file() or f.is_symlink() or not 0 < f.stat().st_size <= 512_000:
        raise ValueError('expected a small regular aggregate file')
    return json.loads(f.read_bytes(), object_pairs_hook=unique)


def pins(p):
    out = {}
    for raw in p.read_text().splitlines():
        if raw.strip() and not raw.startswith('#'):
            h, name = raw.split()[:2]
            if name in out:
                raise ValueError('duplicate pin')
            out[name] = h
    return out


def method(record, data_pins, vendor_pins):
    check = metrics.require
    check(record['eval'] == 'methods_scope_extract' and record['metric'] == 'out_of_scope_f1', 'wrong task')
    check(record['data_sha256'] == data_pins and record['vendor_sha256'] == vendor_pins, 'different data or rule')
    check(record['open']['n'] == 140 and record['nc']['n'] == 23 and
          record['nc']['n_expected'] == 23 and record['nc']['n_excluded'] == 0, 'incomplete reconstruction')
    for k in ('n', 'tp', 'fp', 'fn', 'invalid'):
        check(record['open'][k] + record['nc'][k] == record[k], 'inconsistent cohort counts')
    return metrics.method_counts(record)


def assay(record, data_pins, adapter, tuned):
    check = metrics.require
    check(record['split'] == 'final' and record['data_sha256'] == data_pins and
          'v3_sealed' not in record, 'wrong task or input')
    model = record['model']
    if tuned:
        check(bool(model.get('adapter')) and model['adapter_sha256'] == adapter, 'different LoRA')
    else:
        check(not model.get('adapter') and not model.get('adapter_sha256'), 'base used an adapter')
    growth = record['families']['growth']
    painting = record['families']['cellpainting']
    row = {k: record[k] for k in ('primary', 'load_seconds', 'wall_seconds')}
    row.update(challenge=growth['challenge'], regular=growth['regular'], pairs=painting['pairs'])
    return metrics.qf(row)


def calculate(pairs, source, data_pins, vendor_pins=None):
    check = metrics.require
    methods = source['track'] == 'ft-nemotron'
    check(methods or source['track'] == 'ft-hf', 'unknown entry')
    check(len(pairs) == 3 and all(len(x) == 2 for x in pairs), 'need three complete comparisons')
    if methods:
        check(len(data_pins) == 3 and len(vendor_pins) == 14, 'missing source pins')
    else:
        check(len(data_pins) == 7 and data_pins == source['data_files'], 'missing input pins')
    results = []
    for seed, pair in enumerate(pairs, 1):
        row = []
        for i, record in enumerate(pair):
            check(type(record['seed']) is int and record['seed'] == seed and record['partial'] is False,
                  'partial or wrong seed')
            if methods:
                score = method(record, data_pins, vendor_pins)
            else:
                score = assay(record, data_pins, source['adapter_sha'], i == 1)
            row.append(score)
        results.append(row)
    base, trained = [sum(x)/3 for x in zip(*results)]
    return {'track': source['track'], 'mean': metrics.fmt(base, trained),
            'by_seed': [{'seed': i, **metrics.fmt(*r)} for i, r in enumerate(results, 1)]}


def run(base, trained):
    source = read_json(ROOT / 'counts.json')
    metrics.check_record(source)
    paths = base + trained
    for f in paths:
        if f.name != 'result.json' or f.is_symlink() or any(
                p.lower() == 'sealed' or '_ho_sealed' in p.lower() for p in f.resolve().parts):
            raise ValueError('pass only standard result.json files for the reported task')
    if len({(x.stat().st_dev, x.stat().st_ino) for x in paths}) != 6:
        raise ValueError('pass six separate files')
    if source['track'] == 'ft-nemotron':
        root = ROOT.parent / 'methods_eval/methods_eval'
        data = pins(root / 'DATA.sha256')
        vendor = pins(root / 'vendor/VENDOR.sha256')
    else:
        data = source['data_files']
        vendor = None
    pairs = [(read_json(a), read_json(b)) for a, b in zip(base, trained)]
    return calculate(pairs, source, data, vendor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arm in ('base', 'trained'):
        p.add_argument('--' + arm, nargs=3, required=True, type=Path, metavar=('SEED1','SEED2','SEED3'))
    args = p.parse_args()
    try:
        report = run(args.base, args.trained)
    except (ValueError, TypeError, OSError, KeyError, ArithmeticError, AttributeError) as exc:
        print('Incomplete or incompatible comparison. Check task, seeds, models, hashes and counts.',
              type(exc).__name__, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
