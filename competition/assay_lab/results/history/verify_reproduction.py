"""Verify the arithmetic of one competition entry and the independent invocation."""
import math,json,copy,unittest
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent

def check(cond):
    if not cond:raise ValueError('inconsistent aggregate')
def nat(n):check(type(n)==int and n>=0)
def methods(r):
    for k in ['n','tp','fp','fn','invalid','retries']:nat(r[k])
    check(r['n']==163 and r['tp']+r['fn']==28 and r['fp']<=135)
    check(r['invalid']<=r['retries']<=163 and r['invalid']<=r['fp']+r['fn'])
    z=Fraction(2*r['tp'],2*r['tp']+r['fp']+r['fn'])
    if 'f1' in r:check(abs(float(z)-r['f1'])<=.000050001 and r['n_papers']==95 and r['n_out_of_scope']==28)
    return z
def qwen(r):
    a,b=r['growth'],r['pairs']
    for q,n in ((a,67),(b,192)):
        nat(q['strict'])
        check(q['n']==n and q['strict']<=n)
        check(round(q['strict']/n,4)==q['rate'])
    z=(a['rate']+b['rate'])/2
    check(abs(z-r['primary'])<=.000050001)
    return (Fraction(a['strict'],67)+Fraction(b['strict'],192))/2
def analyze(d):
    m=d['track']=='Methods Reader'
    check(m or d['track']=='Assay Lab')
    names=['base',('r3' if m else 'V3T')]
    result={}
    for t in ('historical','repeat'):
        arms=d[t]
        check(set(arms)==set(names))
        scores=[]
        for name in names:
            rows=arms[name]
            check([z['seed']for z in rows]==[1,2,3])
            vals=[(methods if m else qwen)(r) for r in rows]
            if not m:check(len(set(vals))==1)
            scores.append(sum(vals)/3)
        result[t]=dict(zip(names,[float(v)for v in scores]))
        result[t]['difference_points']=float((scores[1]-scores[0])*100)
    if m:
        for k in ['base','r3','preflight']:
            r=d['recovery'][k]
            check((r['nc_expected'],r['nc_reproduced'],r['nc_excluded'],r['nc_papers'],r['papers_xml_same_as_test'])==(23,23,0,18,18))
        check(round(result['historical']['base'],4)==.7206 and round(result['historical']['r3'],4)==.8148)
    else:
        check(round(result['historical']['base'],4)==.0377 and round(result['historical']['V3T'],4)==.9254)
        check(round(result['repeat']['base'],4)==.0425 and round(result['repeat']['V3T'],4)==.9254)
    return result
def token_bounds(d):
    """Bounds for output tokens in successful application replies, never system cost."""
    check(d['track']=='Methods Reader')
    cap=16384
    intervals={}
    for name in ('base','r3'):
        rows=d['repeat'][name]
        check([r['seed'] for r in rows]==[1,2,3])
        total=0
        retries=0
        scored=Fraction(0)
        for r in rows:
            methods(r)
            nat(r['n_with_tokens'])
            check(r['n']==r['n_with_tokens']==163)
            raw=r['mean_new_tokens']
            check(type(raw) in (int,float) and math.isfinite(raw) and 0<=raw<=cap)
            mean=Fraction(str(raw))
            check((10*mean).denominator==1)
            scored+=mean*r['n']
            total+=r['n']
            retries+=r['retries']
        check(total==489)
        mean=scored/total
        lo=max(0,mean-Fraction(1,20))
        hi=min(cap,mean+Fraction(1,20))+Fraction(retries*cap,total)
        check(lo>0)
        intervals[name]=(mean,retries,lo,hi)
    x,b,xlo,xhi=intervals['base']
    y,r,ylo,yhi=intervals['r3']
    return (x,y,b,r,100*(1-y/x),100*(1-yhi/xlo),100*(1-ylo/xhi))

def check_tokens(d):
    x,y,b,r,nominal,low,high=token_bounds(d)
    check((round(x),round(y),b,r)==(10012,2341,48,12))
    check(Fraction(725,10)<low<nominal<high<80)
    check(round(nominal*10)==766)
    for key,val in [('n_with_tokens',162),('mean_new_tokens',16385),('mean_new_tokens',-1),('mean_new_tokens',1.111),('retries',164)]:
        variant=copy.deepcopy(d)
        variant['repeat']['base'][1][key]=val
        try:token_bounds(variant)
        except ValueError:continue
        raise ValueError('malformed token aggregate passed')
    print('H200 second comparison, same form. Per scored reply %.2f -> %.2f tokens. Retries %d -> %d.'%(float(x),float(y),b,r))
    print('Reduction for scored replies %.3f%%. Including prior replies, bounds before display rounding %.6f%% to %.6f%%.'%(float(nominal),float(low),float(high)))
    print('Five token checks passed. Excludes inputs and network retries. No timing or billing claim.')

def main():
    d=json.loads((P/'reproduction.json').read_bytes())
    y=analyze(d)
    check(y==d['recalculated'])
    if d['track']=='Methods Reader':check_tokens(d)
    for key in ['repeat','historical']:
        for change in [0,1,2]:
            copy_d=copy.deepcopy(d)
            records=copy_d[key]['base']
            if change==0:records.pop()
            elif change==1:records[1]['seed']=1
            elif 'tp'in records[0]:records[0]['tp']+=1
            else:records[0]['pairs']['strict']+=1
            try:analyze(copy_d)
            except ValueError:continue
            raise ValueError('contradictory counts passed')
    print(d['track'])
    for k,v in y.items():print(k,' '.join('%s=%0.6f'%kv for kv in v.items()))
    print('Verified all runs including denominators. Six negative controls passed.')
if __name__=='__main__':main()
