"""Independent checks using made-up pairs, a brute-force oracle and the aggregate release file."""
from itertools import product
from pathlib import Path
import unittest,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import coverage as c

class TestCoverage(unittest.TestCase):
    def test_tables(self):
        # Every 4-observation assignment into nine cells, without the enumeration under test.
        expected={}
        for a in product(range(9),repeat=4):
            t=tuple(tuple(a.count(3*r+k) for k in range(3)) for r in range(3))
            key=tuple(map(sum,t)),tuple(map(sum,zip(*t))),t[0][0]
            expected.setdefault(key,set()).add(t)
        for args,want in expected.items():
            result=[tuple(tuple(x) for x in t) for t in c.tables(*args)]
            self.assertEqual(len(result),len(set(result)))
            self.assertEqual(set(result),want)
    def test_excerpts(self):
        # Two excerpts each with two swaps, independently assign the binary outcome of each arm.
        example={}
        for a in product((0,1),repeat=4):
            for b in product((0,1),repeat=4):
                x,y=([sum(z[:2]),sum(z[2:])] for z in [a,b])
                same=sum(i*j for i,j in zip(a,b))
                joint=sum(i==j==2 for i,j in zip(x,y))
                t=tuple(tuple(list(zip(x,y)).count((i,j)) for j in range(3)) for i in range(3))
                args=sum(a),sum(b),x.count(2),y.count(2),same,joint
                example.setdefault(args,set()).add(t)
        for (a,b,x,y,s,j),tables in example.items():
            def arm(n,full):return dict(blocks=dict(n=2,source=full),flips=dict(source=n))
            out=c.by_excerpt(arm(a,x),arm(b,y),dict(flips=dict(both=s),blocks=dict(both=j)))
            self.assertEqual(out['possible_tables'],len(tables))
            if len(tables)==1:
                self.assertEqual(out['base_rows_r3_columns_0_1_2'],[list(t) for t in next(iter(tables))])
    def test_recorded(self):
        r=c.account(json.loads((here/'source_swap.json').read_bytes()))
        self.assertEqual(r['solved_swaps_by_excerpt']['base_rows_r3_columns_0_1_2'],[[3,0,2],[0,0,3],[0,2,6]])
        self.assertEqual(r['individual_marginal_bounds']['newly_correct_after_unspecified'],[9,10])
        self.assertEqual(r['swap_marginal_bounds']['newly_correct_after_unspecified'],[7,7])
if __name__=='__main__':unittest.main()
