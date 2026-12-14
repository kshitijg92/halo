"""Supplement arithmetic, source pins, and refusal of contradictory summaries."""
import copy,hashlib,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import pair
from panel import need
def read(p):return json.loads((P/p).read_bytes())
def validate():
    files=read('manifest.json')
    need(set(files)=={'run_probe.py','panel.py','structural.py'})
    for f,want in files.items():need(hashlib.sha256((P/f).read_bytes()).hexdigest()==want)
    d=read('summary.json');pair.check(d)
    old=read('retention.json')
    new=d['stages']['off_json']['groups']['prior']['normalized']
    for arm,v in old.items():
        need(v['prior']=={'base':96,'r3':28}[arm])
        need(v['new']==new[arm])
        need(v['both']+v['gained']==v['new']and v['both']+v['lost']==v['prior'])
        need(v['both']+v['gained']+v['lost']+v['neither']==96)
    for s in d['stages']:
        for g in d['stages'][s]['groups']:
            bad=copy.deepcopy(d)
            bad['stages'][s]['groups'][g]['paired']['gain']+=1
            try:pair.check(bad)
            except ValueError:pass
            else:raise ValueError('inconsistent count passed')
    print('Three code digests, 18 matched tables, prior arithmetic and 18 negative controls passed.')
if __name__=='__main__':validate()
