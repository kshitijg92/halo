"""Exhaust all pairs of sequences on five invented cases. No benchmark inputs."""
from itertools import product
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from credit_shift import cell, counts, require, floor_after, evidence_free
from fractions import Fraction


def check(a,b):
    n=len(a)
    left=dict(n=n,strict=a.count(2),verdict=n-a.count(0))
    right=dict(n=n,strict=b.count(2),verdict=n-b.count(0))
    matrix=[[0]*3 for _ in range(3)]
    pair=list(zip(a,b))
    for i,j in pair:
        matrix[i][j]+=1
    binary=dict(left_only=sum(i==2 and j!=2 for i,j in pair),
                right_only=sum(j==2 and i!=2 for i,j in pair),
                both=sum(j==2 and i==2 for i,j in pair),
                neither=sum(j!=2 and i!=2 for i,j in pair))
    z=cell(dict(n=n,state_transition=matrix,binary=dict(strict=binary)),left,right)
    require(z['gained_from_no_verdict']==pair.count((0,2)) and
            z['gained_from_verdict_only']==pair.count((1,2)) and
            z['lost_to_no_verdict']==pair.count((2,0)) and
            z['lost_to_verdict_only']==pair.count((2,1)) and
            z['kept_strict']==pair.count((2,2)), "contribution category")


def main():
    tests=0
    for seq in product(range(3),repeat=10):
        check(seq[:5],seq[5:])
        tests+=1
    nested=0
    for states in product(range(3),repeat=8):
        # 0 means property absent, 1 present without strict success, 2 strict.
        pairs=list(zip(states[:4],states[4:]))
        row=dict(binary=dict(available=dict(right_only=sum(i==0 and j>0 for i,j in pairs),
                                             both=sum(i>0 and j>0 for i,j in pairs))))
        gains=sum(i!=2 and j==2 for i,j in pairs)
        minimum=floor_after(row,dict(gained=gains,kept_strict=pairs.count((2,2))))["available"]
        require(minimum<=pairs.count((1,2)),"lower bound")
        nested+=1
    require(nested==6561,"nested count")
    sample=dict(challenge=dict(verdict=4,strict=2,n=6),pairs=dict(verdict=3,strict=1,n=8))
    free=evidence_free(sample)
    require(Fraction(free['with_free_evidence'])==Fraction(25,48) and Fraction(free['actual'])==Fraction(11,48),"free evidence")
    failures=0
    for m in ([[1]],[[0,0,0]]*3,[[True,0,0]]*3,[[-1,1,1]]*3,[[1.0,0,0]]*3):
        try:
            counts(3,m)
        except ValueError:
            failures+=1
    require(tests==59049 and failures==5,"test count")
    print(tests,"synthetic sequence pairs.",nested,"nested credit checks.",failures,"malformed tables rejected.")


if __name__=="__main__":
    main()
