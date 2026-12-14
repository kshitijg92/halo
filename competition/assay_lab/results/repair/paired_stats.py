"""Integer bounds from aggregate paired tables. No model replies are needed."""
from itertools import product
import argparse,json
from pathlib import Path
FIELDS=('both','base_only','tuned_only','neither')

def require(ok,what):
    if not ok:raise ValueError(what)

def table(z):
    n=z['n']
    t=tuple(z[k] for k in FIELDS)
    require(all(type(v) is int and v>=0 for v in (n,*t)) and n>0 and sum(t)==n,'table')
    return t

def block(total,first,left,right):
    """All possible off-diagonals of one 2x2 block. External margins can absorb the remainder."""
    rest=total-first
    # first, x ; y, rest - x - y
    lower_x=max(0,rest-left[1])
    lower_y=max(0,rest-right[1])
    upper_x=min(left[0]-first,rest-lower_y)
    upper_y=min(right[0]-first,rest-lower_x)
    require(lower_x<=upper_x and lower_y<=upper_y,'inconsistent joint counts')
    return dict(
        left=[left[0]-first-upper_x,left[0]-first-lower_x],
        right=[right[0]-first-upper_y,right[0]-first-lower_y],
        forward=[lower_x,upper_x],backward=[lower_y,upper_y])

def cross(a,b,n):
    """Two independent margin ranges on the corresponding off-diagonal block."""
    require(0<=a[0]<=a[1]<=n and 0<=b[0]<=b[1]<=n,'switch counts')
    return [max(0,a[0]+b[0]-n),min(a[1],b[1])]

def invert(r,n):
    return [n-r[1],n-r[0]]

def origin(z):
    """For each gain and loss, what earlier or later response categories are feasible?"""
    correct,parsed,unfinished=(table(z[k]) for k in ('correct','parsed','unclosed'))
    n=sum(correct)
    require(sum(parsed)==sum(unfinished)==n,'denominator')
    cc,lost,gained,_=correct
    pp,pout,pin,nn=parsed
    uu,ua,ub,_=unfinished
    lc,rc=cc+lost,cc+gained
    lp,rp=pp+pout,pp+pin
    lu,ru=uu+ua,uu+ub
    require(0<=lc<=lp<=n-lu and 0<=rc<=rp<=n-ru,'disjoint states')
    visible=block(pp,cc,(lc,lp-lc),(rc,rp-rc))
    invisible=block(nn,uu,(lu,n-lp-lu),(ru,n-rp-ru))
    wins=dict(parsed_wrong=visible['backward'],unparsed=visible['right'],
              unclosed=cross(invisible['left'],visible['right'],pin),
              other_unparsed=cross(invert(invisible['left'],pin),visible['right'],pin))
    losses=dict(parsed_wrong=visible['forward'],unparsed=visible['left'],
                unclosed=cross(invisible['right'],visible['left'],pout),
                other_unparsed=cross(invert(invisible['right'],pout),visible['left'],pout))
    for d,t in ((wins,gained),(losses,lost)):
        require(d['parsed_wrong']==invert(d['unparsed'],t),'complement')
        require(all(0<=x<=y<=t for x,y in d.values()),'movement count')
    return dict(n=n,both=cc,gains=gained,losses=lost,neither=correct[-1],from_state=wins,to_state=losses)

def three(ab,ac,bc):
    """Sharp bounds on gains for the third model vs the second, split by the first."""
    pairs=[table(v) for v in (ab,ac,bc)]
    n=sum(pairs[0]);require(all(sum(p)==n for p in pairs),'triple denominators')
    a,b,c=pairs[0][0]+pairs[0][1],pairs[0][0]+pairs[0][2],pairs[1][0]+pairs[1][2]
    require(pairs[1][0]+pairs[1][1]==a and pairs[2][0]+pairs[2][1]==b and pairs[2][0]+pairs[2][2]==c,'triple margins')
    x,y,z=[p[0] for p in pairs]
    low=max(0,x+y-a,x+z-b,y+z-c)
    high=min(x,y,z,n-a-b-c+x+y+z)
    require(low<=high,'infeasible triple')
    regained=[y-high,y-low]
    gained=pairs[2][2]
    return dict(n=n,all_correct=[low,high],gains=gained,base_correct_on_gains=regained,
                base_wrong_on_gains=invert(regained,gained))

def describe(fresh,repeat):
    result={'fresh':{},'repeat':{},'three_models':{}}
    for edge,arms in fresh['paired'].items():
        result['fresh'][edge]={}
        for task in ('arc_on','arc_off','gsm8k_on','gsm8k_off'):
            for name in (('all','sensitivity') if task.startswith('arc') else ('all',)):
                result['fresh'][edge][task+'_'+name]=origin(arms[task][name])
    for task in ('arc_on','arc_off','gsm8k_on','gsm8k_off','follow_on','follow_off'):
        for name in (('all','sensitivity') if task.startswith('arc') else ('all',)):
            result['three_models'][task+'_'+name]=three(*(fresh['paired'][k][task][name]['correct']
                        for k in ('base_to_V3C','base_to_V3D','V3C_to_V3D')))
    for task in ('arc_on','arc_off','gsm8k','mmlu'):
        result['repeat'][task]=origin(repeat['paired'][task]['all'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fresh',type=Path)
    p.add_argument('repeat',type=Path)
    args=p.parse_args()
    print(json.dumps(describe(json.loads(args.fresh.read_bytes()),json.loads(args.repeat.read_bytes())),
                     sort_keys=True,indent=2,allow_nan=False))

