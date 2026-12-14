"""Verify the supplementary comparison from completed aggregate reports. Offline, Python 3.11+."""
from pathlib import Path
import argparse,sys,hashlib,json,math,runpy,re
from itertools import combinations
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import criteria,previous,credit_shift,primary_points,shared_answers,paired_stats as pairs
from criteria import need

def sha(b):return hashlib.sha256(b).hexdigest()
def stable(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def unique(items):
    r=dict(items)
    need(len(items)==len(r),'duplicate ledger key')
    return r
def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique)
def check_files(root):
    records=load(root/'inventory.json')
    need(records and records.get('format')=='supplement-1','inventory')
    for k,w in records['files'].items():
        f=root/k
        need(f.is_file() and f.resolve()==f and f.is_relative_to(root) and '..' not in f.parts and re.fullmatch('[a-zA-Z0-9_./-]+',k),'file')
        need(sha(f.read_bytes())==w,'changed '+k)
    for part in ('fresh','repeat','rules'):
        folder=root/part/'job'
        for k,w in load(folder/'manifest.json')['files'].items():
            f=folder/k
            need(f.resolve()==f and f.parent==folder,'file path')
            if f.is_file():need(sha(f.read_bytes())==w,'manifest '+part+'/'+k)
            else:need(k==('arc.json' if part=='rules' else 'questions.json'),'missing '+part+'/'+k)
    return records

def state(t):
    need(0<=t['strict']<=t['verdict']<=t['n'],'strict vs verdict')
    if 'proof_gap' in t:
        need(t['proof_gap']==t['verdict']-t['strict'] and t['cited']==t['wrong_with_proof']+t['strict'] and
             t['cited']<=t['available']<=t['n'] and t['verdict']<=t['answered']<=t['n'],'evidence margins')
    return [t['n']-t['verdict'],t['verdict']-t['strict'],t['strict']]

def cross(row,a,b):
    n=row['n']
    need(n==a['n']==b['n'],'paired total')
    m=row['state_transition']
    need(len(m)==3 and all(len(r)==3 and all(type(v) is int and 0<=v<=n for v in r) for r in m),'transition matrix')
    need(list(map(sum,m))==state(a) and list(map(sum,zip(*m)))==state(b),'state margins')
    need(set(row['binary'])>={'verdict','strict'},'binary outcomes')
    for k,y in row['binary'].items():
        need(all(type(v) is int and v>=0 for v in y.values()) and sum(y.values())==n,'matched categories')
        need(a[k]==y['both']+y['left_only'] and b[k]==y['both']+y['right_only'],'binary margins')
    need(row['binary']['strict']['both']==m[2][2] and row['binary']['verdict']['neither']==m[0][0],'strict and verdict joint')

def inspect_scores(r,dev):
    result=criteria.official(r,dev)
    names=['base','V3C','V3D'] if dev else ['base','V3D']
    for seed,y in r['aggregate_cases'].items():
        arms=y['arms']
        need(set(arms)==set(names),'arms')
        for k in arms:
            cross(y['layout'][k],arms[k]['regular'],arms[k]['challenge'])
            for field in ('label','rule'):
                rows=y['subgroups'][k][field]
                for item in rows.values():state(item)
                for item,number in arms[k]['challenge'].items():
                    need(sum(d[item] for d in rows.values())==number,'challenge subtotal')
        for l,u in combinations(names,2):
            for task in ('challenge','regular','members','pairs'):
                cross(y['matched'][l+'_to_'+u][task],arms[l][task],arms[u][task])
    return result

def check_runs(root):
    data=check_files(root)
    pins=load(root/'fit.json')
    pre=load(root/'training/preflight.json')
    for f,k in (('v3d.yaml','recipe'),('rehearsal.py','generator'),('repair.jinja','template')):
        need(sha((root/'training'/f).read_bytes())==pre[k],k)
    need(pins['input']==dict(rows=pre['rows'],files={'train.jsonl':pre['training'],'v3d.yaml':pre['recipe'],'repair.jinja':pre['template']}),'fit inputs')
    need(pins['checkpoints']==[468,936,1404,1872],'checkpoints')
    train=pins['summary']
    need(train['steps']==pre['steps']==1872 and train['epoch']==2.0 and train['norm']>0 and math.isfinite(train['norm']),'final fit')
    need(train['tensors']>10 and train['logs'] and all(math.isfinite(s['loss']) and s['loss']>0 for s in train['logs']),'training progress')
    selection=load(root/'selection.json')
    need(train['weights']==selection['adapter_sha'],'adapter')
    for location,h in selection['documents'].items():
        need(sha((root/'design'/Path(location).name).read_bytes())==h,'decision document')
    reports={s:load(root/s/'scores.json') for s in ('fresh','repeat','rules')}
    for name,x in reports.items():
        job=root/name/'job'
        need(x['complete'] and x['adapter_sha256']==train['weights'] and
             x['model_revision']=='b968826d9c46dd6066d109eabc6255188de91218','model check')
        m=sha((job/'manifest.json').read_bytes())
        need(x['manifest_sha256']==m and stable(x['input_checks'])==data['input_checks'][name],name+' panel')
        if name!='rules':
            v=runpy.run_path(str(job/'verify.py'))
            v['verify'](x,m,train['weights'],train['config'])
        else:
            need(load(job/'manifest.json')['adapter_config']==train['config'],'challenge config')
            need(x['limits']['budget_seconds_per_arm']==245 and x['limits']['batch']==32 and x['limits']['seeds']==20261213,'challenge limits')
    fresh,repeat=reports['fresh'],reports['repeat']
    need(fresh['budget_seconds']==3210 and repeat['budget_seconds']==2880,'panel budgets')
    need(previous.earlier(root.parent)==load(root/'previous.json'),'earlier measurements')
    need(pairs.describe(fresh,repeat)==load(root/'bounds.json'),'paired bounds')
    need(shared_answers.describe(fresh,repeat)==load(root/'shared_answers.json'),'readable subset')
    checks,stops=criteria.compare_general(fresh,repeat)
    ordinary=load(root/'development.json')
    dev=inspect_scores(ordinary,True)
    if dev['scores'][-1]['primary']<.7:stops.append('development')
    need(selection['status']==('hold V3D' if stops else 'propose V3D') and stops==selection['exceptions'],'decision')
    need(dev==selection['dev'] and checks==selection['general'] and
         criteria.logic(reports['rules'])==selection['fictional'],'counts')
    final=root/'paired_final.json'
    need(('paired_final.json' in data['files'])==final.is_file()==(not stops),'final comparison conditional')
    if not stops:inspect_scores(load(final),False)
    need(credit_shift.describe(root)==load(root/"shifts.json"),"transition report")
    need(primary_points.observed(root)==load(root/"points.json"),"primary score rows")
    return dict(status=selection['status'],exceptions=stops,adapter=train['weights'],checked_families=len(checks),
                development=dev['scores'][-1]['primary'],final_comparison=final.exists())

if __name__=='__main__':
    print(json.dumps(check_runs(HERE),sort_keys=True))

