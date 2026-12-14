"""Only summary arithmetic by default. Optionally intersect the two publication identifier columns."""
from pathlib import Path
import json,re,sys,math,argparse,copy
def check(v):
    if not v:raise ValueError("aggregate check failed")
def identifiers(path):
    pub=set();doi=set();unknown=n=0
    with path.open(encoding='utf-8')as lines:
        for line in lines:
            row=json.loads(line)
            x=row['pmcid'].strip().upper()
            check(re.fullmatch('PMC[0-9]+',x))
            pub.add(x)
            s=(row.get('doi') or '').strip().lower()
            s=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:)','',s).rstrip('.,;)]}')
            if s:doi.add(s)
            else:unknown+=1
            n+=1
    return (n,pub,doi,unknown)
def intersection(a,b):
    return dict(train=a[0],train_unique_papers=len(a[1]),train_unique_doi=len(a[2]),train_no_doi_rows=a[3],
            eval=b[0],eval_unique_papers=len(b[1]),eval_unique_doi=len(b[2]),eval_no_doi_rows=b[3],
            common_papers=len(a[1]&b[1]),common_doi=len(a[2]&b[2]))
def verify(d):
    check(set(d)=={'selection','id_intersection','earlier_offline'})
    r=d['selection']
    check(all(type(x)==int and x>=0 for x in r.values()))
    check(r['teacher_candidates']==2550 and r['teacher_candidates']-r['external_validation']==r['submitted_to_filter'])
    check(r['submitted_to_filter']-r['disagreed']-r['quote_check_failed']==r['passed'])
    check(r['passed']-r['internal_validation']==r['training_before_length'])
    check(r['training_before_length']-r['reasoning_over_4096']==r['training_before_licence'])
    check(r['training_before_licence']-r['paper_licence_excluded']==r['training_after_licence']==704 and r['flag_for_exclusion']==277)
    c=d['id_intersection']
    check(c==dict(train=704,train_unique_papers=430,train_unique_doi=427,train_no_doi_rows=3,eval=163,eval_unique_papers=95,
            eval_unique_doi=94,eval_no_doi_rows=1,common_papers=0,common_doi=0))
    both={'base_on_extract','r3_extract'}
    off=d['earlier_offline']
    check(set(off)=={'L1','P'}and set(off['L1'])==both and set(off['P'])==both|{'base_on_direct','r3_direct','keyword'})
    for k,t in off.items():
        pos=43 if k=='L1' else 28
        for name,s in t.items():
            a,b,z=s['tp'],s['fp'],s['fn']
            check(all(type(v)==int and v>=0 for v in (a,b,z,s['invalid'])))
            check(s['n']==163 and a+z==pos and b<=163-pos and s['invalid']<=b+z)
            check(math.isclose(s['f1'],2*a/(2*a+b+z),abs_tol=1e-12))
            if name=='keyword':check(s['mean_new_tokens']is None and s['n_with_tokens']==0)
            else:check(s['mean_new_tokens']>0 and s['n_with_tokens']==163)
            if k=='L1':
                for j in ('mean_new_tokens','invalid'):check(s[j]==off['P'][name][j])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--training',type=Path)
    ap.add_argument('--claims',type=Path)
    args=ap.parse_args()
    d=json.loads(Path(__file__).with_name("facts.json").read_bytes())
    verify(d)
    for section,key in [('selection','disagreed'),('id_intersection','common_papers'),('id_intersection','common_doi')]:
        t=copy.deepcopy(d);t[section][key]+=1
        try:verify(t)
        except ValueError:pass
        else:raise ValueError("unexpected match")
    for k,s in d['earlier_offline'].items():
        for name in s:
            t=copy.deepcopy(d);t['earlier_offline'][k][name]['fp']+=1
            try:verify(t)
            except ValueError:pass
            else:raise ValueError("unexpected F1 match")
    print('Training selection, seven historical aggregate rows and ten negative controls passed.')
    check(bool(args.training)==bool(args.claims))
    if args.training:
        check(intersection(identifiers(args.training),identifiers(args.claims))==d['id_intersection'])
        print('Both PMCID and available DOI intersections are empty. No text similarity was tested.')
if __name__=='__main__':
    try:main()
    except (ValueError,TypeError,KeyError,UnicodeError,OSError,AttributeError):
        print('Could not confirm the inputs or the aggregate record.',file=sys.stderr)
        sys.exit(1)
