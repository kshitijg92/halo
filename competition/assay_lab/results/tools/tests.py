"""Checks use only fabricated data. No service, checkpoint or external packages required."""
import unittest,sys,json,re,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import panel as gen
from structural import classify,call,typed,parse
from run_probe import views,render
OLD,NEW=gen.panel()
def native(r,reverse=False):
    g=r['gold']
    order=list(g['arguments'].items())
    if reverse:order.reverse()
    fields=''.join(f'<parameter={k}>\n{v}\n</parameter>\n' for k,v in order)
    return f"<tool_call>\n<function={g['name']}>\n{fields}</function>\n</tool_call>"
def score(r,s,kind='json',on=False):
    return classify(r,kind,('on'if on else'off'),s,s)
class Check(unittest.TestCase):
    def test_panel(self):
        self.assertEqual((OLD,NEW),gen.panel())
        self.assertEqual(len({i['prompt']for i in OLD+NEW}),256)
    def test_grammar(self):
        for r in OLD+NEW:
            if r['group']=='direct':
                for k in ('native','json'):
                    self.assertTrue(score(r,r['gold'],k)['correct'])
                    self.assertFalse(score(r,' '+r['gold']+'!',k)['correct'])
                    self.assertFalse(score(r,'<think>'+r['gold'],k)['correct'])
                continue
            g=r['gold']
            x=json.dumps(g,sort_keys=True)
            tag=native(r,True)
            self.assertTrue(score(r,x)['correct'])
            self.assertFalse(score(r,x,'native')['correct'])
            self.assertTrue(score(r,tag,'native')['correct'])
            self.assertFalse(score(r,tag)['correct'])
            self.assertEqual(score(r,tag)['error'],'native_instead')
            self.assertTrue(score(r,'I will check.\n'+tag,'native')['correct'])
            self.assertFalse(score(r,'I will check.\n'+tag,'native')['strict_without_preface'])
            for s in (x,tag):
                t='json' if s==x else 'native'
                self.assertFalse(score(r,s,t,True)['correct'])
                self.assertTrue(score(r,'reason</think>'+s,t,True)['correct'])
                self.assertFalse(score(r,s+' plus',t)['correct'])
                self.assertFalse(score(r,s+s,t)['correct'])
                self.assertFalse(score(r,s.replace(g['name'],'wrong'),t)['correct'])
                self.assertFalse(score(r,s.replace(str(list(g['arguments'].values())[0]),'BLAH'),t)['correct'])
            self.assertEqual(score(r,'~~~'.replace('~',chr(96))+'json\n'+x+'\n'+chr(96)*3)['error'],'exact_fence')
            self.assertEqual(score(r,'Result '+x)['error'],'object_inside_extra_text')
            self.assertFalse(score(r,'Result '+x)['correct'])
            self.assertFalse(score(r,'{"extra":true,'+x[1:])['correct'])
    def test_ambiguous(self):
        x=OLD[0]
        z=native(x)
        first=re.search('(?s)<parameter=.*?</parameter>',z)[0]
        for s in ('<tool_call>'+z,z+' text',z+z,z.replace(first,first+first),z.replace(first,''),z[:-1]):
            self.assertFalse(score(x,s,'native')['correct'])
        self.assertIsNone(parse('{"arg":"a","arg":"b"}'))
        self.assertIsNone(parse('{"arg":{"k":1,"k":1}}'))
        self.assertIsNone(parse('{"arg":NaN}'))
        self.assertFalse(typed({'field':1},{'field':True}))
        self.assertFalse(typed({'field':1},{'field':1.0}))
    def test_preserve_tags(self):
        class Tok:
            all_special_tokens=['<tool_call>','</tool_call>','<think>','</think>','<|im_end|>']
            eos_token='<|im_end|>'
            def decode(self,tokens,skip_special_tokens=False):return ''.join(tokens)
        tags=native(OLD[0])
        plain,tagged=views(Tok(),list(tags+'<|im_end|>'))
        self.assertEqual(tagged,tags)
        self.assertNotIn('<tool_call>',plain)
        self.assertTrue(classify(OLD[0],'native','off',plain,tagged)['correct'])
    def test_contract(self):
        from structural import observed
        r=OLD[0]
        x=native(r)
        for mode,text in [('off',x+'</think>'+x),('on','</think>'+x+'</think>'+x)]:
            outcome=observed(r,'native',mode,text,text,'stop')
            self.assertEqual((outcome['correct'],outcome['bad_delimiters'],outcome['normalized_only']),(False,True,True))
        j=json.dumps(r['gold'])
        self.assertFalse(observed(r,'json','off',j,'<tool_call>'+j+'</tool_call>','stop')['correct'])
        self.assertFalse(observed(r,'json','off',j,j,'length')['correct'])
        self.assertTrue(observed(r,'json','off',j,j,'stop')['right_name_parsed'])
        self.assertFalse(observed(r,'json','off',j[:-2]+'}}',j,'other')['correct'])
        for row in OLD+NEW:
            for k in ['json','native','required']:
                s=row['gold'] if row['group']=='direct'else (json.dumps(row['gold']) if k=='json' else native(row))
                for mode,txt in [('off',s),('on','private</think>'+s)]:
                    result=observed(row,k,mode,txt,txt,'stop')
                    self.assertTrue(result['correct']and result['normalized_correct'])
        dup='{"name":"a","name":"b","arguments":{}}'
        self.assertTrue(observed(r,'json','off',dup,dup,'stop')['has_duplicate'])
    def test_choice_condition(self):
        class Model:
            def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,enable_thinking,**kw):
                prefix='<tools>'if 'tools'in kw else ''
                return prefix+messages[0]['content']+('<think>'if enable_thinking else '<think></think>')
            def __call__(self,t,**kw):return dict(input_ids=list(t.encode()))
        m=Model()
        for k in ['json','native','required']:
            p=render(m,NEW,'off',k)
            for a,b in zip(NEW,p):
                self.assertEqual('Use exactly one available function' in bytes(b).decode(),k=='required' and a['group']!='direct')
if __name__=='__main__':unittest.main()
