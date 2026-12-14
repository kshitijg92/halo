"""Post hoc integer accounting from the paired margins. No individual answers are used."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

def need(x,msg):
    if not x:raise ValueError(msg)

def tables(row,col,known):
    """All nonnegative 3x3 tables with supplied margins and the (0,0) cell fixed."""
    if sum(row)!=sum(col) or min(*row,*col,known)<0:return
    a=known
    for b in range(min(row[0]-a,col[1])+1):
        c=row[0]-a-b
        for d in range(min(col[0]-a,row[1])+1):
            g=col[0]-a-d
            for e in range(min(row[1]-d,col[1]-b)+1):
                f=row[1]-d-e
                h=col[1]-b-e
                i=row[2]-g-h
                if i>=0 and c+f+i==col[2]:yield [[a,b,c],[d,e,f],[g,h,i]]

def limits(rows):
    need(rows,'inconsistent margins')
    return {k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in rows[0]}

def switching(a,b,j):
    def counts(x):
        n=x['n']
        return x['source'],x['explicit']-x['source'],n-x['explicit']
    out=[]
    for t in tables(counts(a),counts(b),j['both']):
        # The rows and columns are correct, explicitly wrong, unspecified.
        out.append(dict(newly_correct_after_unspecified=t[2][0],corrected_explicit_error=t[1][0],
                        correct_became_wrong=t[0][1],correct_became_unspecified=t[0][2],
                        jointly_explicit=sum(sum(r[:2]) for r in t[:2]),
                        net_correct_on_jointly_explicit=t[1][0]-t[0][1]))
    return limits(out)

def pair_commitments(x):
    # Each table cell is a count of swaps. If one version is unspecified it is class 2.
    return dict(n=x['n'],source=x['source'],explicit=x['both_explicit'])

def by_excerpt(a,b,j):
    # Group the two swaps from each original excerpt. Order of rows/columns is 2, 1, 0.
    def solve(x):
        n=x['blocks']['n']
        two=x['blocks']['source']
        one=x['flips']['source']-2*two
        return two,one,n-two-one
    poss=[]
    for t in tables(solve(a),solve(b),j['blocks']['both']):
        # Each (2,2) means two shared successes. (2,1) and (1,2) each mean one.
        # (1,1) could have the same success or the two opposite successes.
        required=j['flips']['both']-2*t[0][0]-t[0][1]-t[1][0]
        if 0<=required<=t[1][1]:
            poss.append(t)
    need(poss,'impossible shared successes')
    return dict(possible_tables=len(poss),base_rows_r3_columns_0_1_2=[r[::-1] for r in poss[0][::-1]] if len(poss)==1 else None,
                changes=limits([dict(plus_two=t[2][0],plus_one=t[2][1]+t[1][0],tied=sum(t[i][i] for i in range(3)),
                              minus_one=t[0][1]+t[1][2],minus_two=t[0][2]) for t in poss]))

def account(report):
    import verify
    verify.verify(report)
    arms={x['arm']:x['methods']['final'] for x in report['runs']}
    a,b=arms['base'],arms['r3']
    need(all(x['readable']==x['n']==64 for x in (a,b)),'unreadable')
    j=report['paired']['joint']['final']
    return dict(individual_marginal_bounds=switching(a,b,j['source']),
                swap_marginal_bounds=switching(pair_commitments(a['flips']),pair_commitments(b['flips']),j['flips']),
                solved_swaps_by_excerpt=by_excerpt(a,b,j))

if __name__=='__main__':
    import verify
    arg,=sys.argv[1:]
    d=json.loads(Path(arg).read_bytes(),object_pairs_hook=verify.unique)
    print(json.dumps(account(d),indent=2,sort_keys=True,allow_nan=False))
