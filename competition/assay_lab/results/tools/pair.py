"""Pair only the fictional tool panels. Python 3.11+, no third-party dependencies."""
from pathlib import Path
import json,sys,os,collections,argparse,itertools,hashlib
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P if (P/'panel.py').exists()else P/'prepared'))
from panel import need,panel,digest
PANELS=panel()
GROUPS={k:[row for part in PANELS for row in part if row['group']==k]for k in ['prior','new','direct']}
STAGES=[m+'_'+k for m in ('off','on')for k in ('json','native','required')]
METRICS='bad_delimiters cap correct ends_brace has_duplicate has_fence has_schema_names lexical markup_lost named new_tokens normalized_correct normalized_only normalized_parsed other parsed prompt_tokens right_name_parsed robust_only starts_brace strict_without_preface tool_markup unfinished'.split()
CATEGORIES='invalid correct not_stopped unfinished unneeded_call other_direct exact_fence object_inside_extra_text native_instead other_object json_instead wrong_native'.split()
def paired(a,b):
    need(len(a)==len(b)and set(a+b)<=set('01'))
    t=collections.Counter(zip(a,b,strict=True))
    return dict(n=len(a),base=a.count('1'),r3=b.count('1'),both=t['1','1'],gain=t['0','1'],loss=t['1','0'],neither=t['0','0'])
def validpair(z,n):
    need(set(z)==set('n base r3 gain loss both neither'.split())and all(type(k)==int and k>=0 for k in z.values()))
    need(z['n']==n and z['both']+z['gain']+z['loss']+z['neither']==n)
    need(z['both']+z['gain']==z['r3'] and z['both']+z['loss']==z['base'])
def verify_stats(s,n):
    need(set(s)==set(METRICS+['n','categories']) and s['n']==n)
    for k in METRICS:
        need(type(s[k])==int and s[k]>=0)
        if not k.endswith('tokens'):need(s[k]<=n)
    c=s['categories']
    need(set(c)<=set(CATEGORIES)and all(type(x)==int and x>0 for x in c.values()))
    need(sum(c.values())==n and c.get('correct',0)==s['correct'])
    need(c.get('not_stopped',0)==s['cap']+s['other'])
    need(s['strict_without_preface']<=s['correct']<=s['parsed'])
    need(s['normalized_correct']==s['correct']+s['normalized_only']-s['robust_only'])
    need(s['normalized_correct']<=s['normalized_parsed']<=n)
    need(s['new_tokens']>0 and s['prompt_tokens']>0)
def analyze(base,r3):
    for r in (base,r3):
        need(r['protocol']=='call-2'and r['complete'] and set(r['stages'])==set(STAGES))
        need(r['panel']==digest(PANELS)and r['batching']==[96,160])
    need(base['versions']==r3['versions'])
    out={'versions':base['versions'],'panel':digest(PANELS),'stages':{}}
    for s in STAGES:
        a,b=[u['stages'][s]for u in (base,r3)]
        lim=128 if s.startswith('off')else 4096
        need(a['limit']==b['limit']==lim and a['inputs']==b['inputs'])
        need(len(a['inputs'])==64 and set(a['inputs'])<=set('0123456789abcdef'))
        x=out['stages'][s]=dict(token_sha256=a['inputs'],limit=lim,groups={})
        for g,rows in GROUPS.items():
            p,q=(r['results'][g]for r in (a,b))
            for r in (p,q):
                o=r['observations']
                verify_stats(o,len(rows))
                for key,m in [('success_bits','correct'),('normalized_bits','normalized_correct')]:
                    need(len(r[key])==len(rows)and r[key].count('1')==o[m])
            z=x['groups'][g]=dict(base=p['observations'],r3=q['observations'],paired=paired(p['success_bits'],q['success_bits']),
                normalized=paired(p['normalized_bits'],q['normalized_bits']))
            if g!='direct':
                z['operators']={}
                for name in sorted(set(row['gold']['name']for row in rows)):
                    idx=[i for i,v in enumerate(rows)if v['gold']['name']==name]
                    z['operators'][name]=paired(*(''.join(r['success_bits'][i]for i in idx)for r in [p,q]))
    check(out)
    return out
def check(d):
    need(d['panel']==digest(PANELS) and set(d['stages'])==set(STAGES))
    need(set(d['versions'])=={'torch','transformers','vllm'})
    for s in STAGES:
        t=d['stages'][s];need(set(t['groups'])==set(GROUPS))
        need(t['limit']==(128 if s.startswith('off')else 4096))
        for g,rows in GROUPS.items():
            r=t['groups'][g]
            for arm in ['base','r3']:
                verify_stats(r[arm],len(rows))
                need(r[arm]['correct']==r['paired'][arm]and r[arm]['normalized_correct']==r['normalized'][arm])
                if g!='direct':need(r[arm]['correct']<=r[arm]['right_name_parsed'])
            need(r['base']['prompt_tokens']==r['r3']['prompt_tokens'])
            validpair(r['paired'],len(rows))
            validpair(r['normalized'],len(rows))
            if g!='direct':
                ops=collections.Counter(row['gold']['name']for row in rows)
                need(set(r['operators'])==set(ops))
                for fn,n in ops.items():validpair(r['operators'][fn],n)
                for key,count in r['paired'].items():need(count==sum(h[key]for h in r['operators'].values()))
    return True
def report(d):
    check(d)
    print('setting / group / n / base / r3 / r3-only / base-only')
    for s,t in sorted(d['stages'].items()):
        for g,j in t['groups'].items():
            print(s,g,*[j['paired'][k]for k in ('n','base','r3','gain','loss')])
    print('Checked all paired tables and categories.')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--base',type=Path);ap.add_argument('--r3',type=Path);ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    if a.verify:
        report(json.loads(a.verify.read_bytes()));return
    need(a.base and a.r3 and a.out)
    d=analyze(*[json.loads(k.read_bytes())for k in (a.base,a.r3)])
    with a.out.open('x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
    report(d)
if __name__=='__main__':main()
