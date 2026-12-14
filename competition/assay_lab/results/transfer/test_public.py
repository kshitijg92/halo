"""Offline checks for the scorer, synthetic contrasts, and grouped analysis. No model or parquet needed."""
import unittest,json,hashlib,sys,itertools
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import compare,fixture as f,run_probe as probe
class Check(unittest.TestCase):
    def test_frozen(self):
        files=json.loads((P/'manifest.json').read_text())
        self.assertEqual(len(files),6)
        for name,w in files.items():
            p=P/name
            if name.endswith('.py') or p.exists():self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),w)
    def test_fictional_table(self):
        t=f.table_cases()
        self.assertEqual(len({r['prompt']for r in t}),288)
        self.assertEqual(Counter(r['gold']for r in t),{'PRIOR':144,'CURRENT':144})
        self.assertTrue(all(f.table_script(r['prompt'])==r['gold'] for r in t))
        self.assertTrue(all(f.score_ours('table',r,r['gold'])['strict']for r in t))
        self.assertFalse(any(f.score_ours('table',r,r['gold']+'.')['strict']for r in t))
    def test_word_counts(self):
        t=f.table_cases()
        import re
        for i,j,h in itertools.product(range(24),range(2),['EMPTY','CURRENT','PRIOR']):
            a,b=[r for r in t if r['block']==i and r['target']==j and r['hint']==h]
            self.assertNotEqual(a['gold'],b['gold'])
            def multiset(r):return Counter(re.findall(r'\w+|[^\w\s]',r['prompt']))
            self.assertEqual(multiset(a),multiset(b))
            self.assertEqual(a['prompt'].split('\nNotes\n')[0],b['prompt'].split('\nNotes\n')[0])
    def test_leading_letter_and_termination(self):
        fake={'gold':'C','n_options':4}
        self.assertTrue(probe.test('arc',fake,'C',False)['correct'])
        self.assertFalse(probe.test('arc',fake,'C',True)['correct'])
        self.assertFalse(probe.test('arc',fake,'C</think>\nD',True)['correct'])
        self.assertTrue(probe.test('arc',fake,'D</think>\nC',True)['correct'])
        self.assertFalse(probe.test('arc',fake,'<think>C',False)['parsed'])
        self.assertFalse(probe.test('gsm8k',{'gold':'45'},'45',True)['correct'])
        self.assertTrue(probe.test('gsm8k',{'gold':'45'},'\\boxed{45}',False)['strict'])
    def test_tools_and_instructions(self):
        self.assertIsNone(f.parse_json('{"a":0,"a":1}'))
        self.assertIsNone(f.parse_json('{"arguments":{"i":1,"i":1}}'))
        for row in f.tool_cases():
            obj=row['gold']
            s=json.dumps(obj)
            self.assertTrue(probe.test('tool',row,s,False)['strict'])
            self.assertFalse(probe.test('tool',row,'~~~'+s,False)['correct'])
            self.assertFalse(probe.test('tool',row,s,True)['correct'])
            y=json.loads(s)
            for k,v in y['arguments'].items():
                if type(v)==int:y['arguments'][k]=float(v)
            if json.dumps(y)!=s:self.assertFalse(probe.test('tool',row,json.dumps(y),False)['correct'])
        for r in f.text_cases():
            self.assertTrue(probe.test('instruction',r,'\n'+r['gold']+' ',False)['correct'])
            self.assertFalse(probe.test('instruction',r,r['gold']+'.',False)['correct'])
    def test_grouping(self):
        t=f.table_cases()
        for v,expect in (([1]*288,(24,144)),([0]*288,(0,0)),([r['gold']=='CURRENT'for r in t],(0,0)),
                        ([r['block']==5 for r in t],(1,6)),([r['switch']==0 for r in t],(0,0))):
            for columns,n in zip((['block'],['block','target','hint']),expect):self.assertEqual(sum(compare.groups(t,v,columns)),n)
        xs=[int(r['condition']=='aligned')for r in t]
        self.assertEqual(compare.answer_switches(t,xs)['aligned_but_not_opposed'],96)
        p=compare.paired([0,0,1,1,1],[0,1,1,0,0])
        self.assertEqual((p['gain'],p['loss'],p['both'],p['neither'],p['delta_pp']),(1,2,1,1,-20))
    def test_malformed_vector(self):
        x={'success_bits':{'tool':'1'*96},'summary':{'tool':dict(n=96,correct=96,parsed=96,unclosed=0,strict=96)}}
        self.assertTrue(all(compare.vector(x,'tool')))
        for s in ('1'*95,'1'*96+'0','1'*95+'x','0'*96):
            x['success_bits']['tool']=s
            with self.assertRaises(ValueError):compare.vector(x,'tool')
if __name__=='__main__':unittest.main()
