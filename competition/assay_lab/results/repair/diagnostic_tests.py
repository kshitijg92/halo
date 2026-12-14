"""Exhaustive checks against enumerated small data sets, including cases with no disagreements."""
from collections import defaultdict
from itertools import combinations_with_replacement,product
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_stats import origin,three,FIELDS

def pair(t):
    x=list(t)
    return tuple(x.count(a) for a in [(True,True),(True,False),(False,True),(False,False)])
def convert(t):
    return dict(n=sum(t),**dict(zip(FIELDS,t)))
def endpoints(rows,k):
    v=[t[k] for t in rows]
    return [min(v),max(v)]

class Bounds(unittest.TestCase):
    def test_categories(self):
        # C correct, W parsed but wrong, U unclosed, O any other unparsed reply
        sets=defaultdict(list)
        histories=0
        for n in range(1,6):
            for rows in combinations_with_replacement(tuple(product('CWUO',repeat=2)),n):
                key=tuple(pair((a in group,b in group) for a,b in rows) for group in ('C','CW','U'))
                sets[key].append(tuple(rows.count(v) for v in [('W','C'),('U','C'),('O','C'),('C','W'),('C','U'),('C','O')]))
                histories+=1
        self.assertEqual(histories,20348)
        for key,v in sets.items():
            r=origin(dict(zip(('correct','parsed','unclosed'),map(convert,key))))
            for i,cat in enumerate(('parsed_wrong','unclosed','other_unparsed')):
                self.assertEqual(r['from_state'][cat],endpoints(v,i))
                self.assertEqual(r['to_state'][cat],endpoints(v,i+3))
    def test_three(self):
        sets=defaultdict(list)
        for n in range(1,8):
            for rows in combinations_with_replacement(tuple(product((0,1),repeat=3)),n):
                key=tuple(pair((r[a],r[b]) for r in rows) for a,b in ((0,1),(0,2),(1,2)))
                sets[key].append(tuple(rows.count(k) for k in ((1,1,1),(1,0,1),(0,0,1))))
        for key,v in sets.items():
            bounds=three(*map(convert,key))
            for i,k in enumerate(('all_correct','base_correct_on_gains','base_wrong_on_gains')):
                self.assertEqual(bounds[k],endpoints(v,i))
    def test_failed_hypotheses(self):
        diagonal=convert((1,0,0,1))
        switched=convert((0,1,1,0))
        self.assertRaises(ValueError,three,switched,switched,switched)
        self.assertRaises(ValueError,three,diagonal,diagonal,switched)
        self.assertRaises(ValueError,origin,dict(correct=diagonal,parsed=switched,unclosed=diagonal))
        self.assertRaises(ValueError,origin,dict(correct=switched,parsed=diagonal,unclosed=diagonal))
        self.assertRaises(ValueError,origin,dict(correct=switched,parsed=convert((1,1,1,2)),unclosed=diagonal))
        bad=diagonal.copy()
        bad['both']=True
        self.assertRaises(ValueError,origin,dict(correct=bad,parsed=diagonal,unclosed=diagonal))
if __name__=='__main__':unittest.main()

