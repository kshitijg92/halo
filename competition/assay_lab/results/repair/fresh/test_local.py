"""Exercise the private transfer runner without transformer weights or inference."""
from pathlib import Path
import hashlib,json,sys,os,tempfile,copy,unittest
from types import SimpleNamespace
from unittest.mock import patch
from collections import defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'job'))
import run_probe as r
import verify as V
class Tok:
    pad_token_id=r.PAD
    def convert_tokens_to_ids(self,name):
        assert name=="<|im_end|>"
        return r.EOS[0]


def stage(model,tok,torch,tf,task,examples,deadline):
    tables=defaultdict(list)
    def intro(i):
        if model.arm=="V3C" and i%3==0:return "<think>\n"
        if model.arm=="V3D" and i%2==0:return "<think>\n\n</think>\n\n"
        return "<think>x</think>\n" if task.endswith("_on") else ""
    for i,(record,_) in enumerate(examples):
        goal=record["gold"]
        if task.startswith('gsm8k'):goal=r"\boxed{"+goal+"}"
        answer=intro(i)+goal
        tokens=list(map(ord,answer))+[r.EOS[0]]
        assert len(tokens)<=r.CAPS[task]
        if model.arm=="base" and i==4:tokens=[ord('x')]*r.CAPS[task]
        decode=lambda ids,**kwargs:"".join(map(chr,ids))
        r.evaluate_batch(SimpleNamespace(decode=decode),task,[(record,[])],[tokens],tables)
    return dict(tables)
class Model:
    arm="base"
    def eval(self):return self
    def named_parameters(self):return [('test.lora_B',None)]
    def modules(self):return []
    @classmethod
    def from_pretrained(cls,*a,**kw):return cls()
class Attach:
    @staticmethod
    def from_pretrained(model,path,**kw):model.arm=Path(path).name;return model


def mock():
    m,d=r.checks()
    cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,get_device_name=lambda i:"offline test",
                         empty_cache=lambda:None)
    modules={'torch':SimpleNamespace(cuda=cuda,manual_seed=lambda _:None,bfloat16="dummy",__version__="offline"),
             'transformers':SimpleNamespace(AutoModelForCausalLM=Model,__version__="offline",
                                 AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:Tok())),
             'peft':SimpleNamespace(PeftModel=Attach,__version__="offline")}
    def fixtures(tok,data):
        batches={t:[(x,[0]) for x in data[t.split('_')[0]]] for t in r.CAPS}
        checks={t:dict(n=len(v),max_prompt=2,token_ids_sha256='e'*64,prompts_sha256='0'*64) for t,v in batches.items()}
        return batches,checks
    old=r.digest
    def digest(p):
        return r.PRIOR[p.name] if p.parent.name=='V3C' else old(p)
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        x=Path(scratch)
        args=SimpleNamespace(model=x/'base',prior=x/'V3C',adapter=x/'V3D',adapter_sha='a'*64,
                             config_sha='b'*64,budget_seconds=3210,out=x/'result.json')
        (x/'V3C').mkdir()
        (x/'V3C/adapter_model.safetensors').touch()
        import contextlib,io
        with patch.dict(sys.modules,modules),patch.object(r,'model_files',lambda *args:None),patch.object(r,'digest',digest),\
            patch.object(r,'fixtures',fixtures),patch.object(r,'score_stage',stage),contextlib.redirect_stdout(io.StringIO()):
            r.run(args,m,d)
        result=json.loads(args.out.read_bytes())
        return result


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=mock()
        cls.pins=(r.digest(HERE/'job/manifest.json'),'a'*64,'b'*64)
    def test_adversarial(self):
        for path,value in (
                (('complete',),False),(('prior','adapter_config.json'),'c'*64),
                (('arms','base','arc_on','groups','all','n'),78),
                (('arms','V3C','arc_on','groups','all','unclosed'),0),
                (('arms','V3D','follow_on','groups','copy','correct'),1),
                (('arms','V3D','follow_off','groups','copy','raw'),'forbidden'),
                (('arms','V3D','gsm8k_on','groups','all','new_tokens'),3),
                (('arms','V3D','arc_off','groups','sensitivity','empty'),0),
                (('paired','base_to_V3D','arc_on','all','correct','both'),77),
                (('paired','V3C_to_V3D','arc_off','all','strict','n'),60)):
            d=copy.deepcopy(self.report)
            p=d
            for key in path[:-1]:p=p[key]
            p[path[-1]]=value
            with self.assertRaises(ValueError,msg=str(path)):V.verify(d,*self.pins)
    def test_known(self):
        self.assertTrue(V.verify(self.report,*self.pins))
        self.assertLess(len(r.blob(self.report)),570000)
        self.assertEqual(self.report['arms']['V3C']['arc_on']['groups']['all']['unclosed'],27)
        self.assertEqual(self.report['arms']['V3D']['arc_on']['groups']['all']['correct'],80)
    def test_parser(self):
        item={"gold":"green"}
        for response in ["<think>green","<think>a</think><think>green","</think>green","green.","Green"]:
            self.assertFalse(r.constrained(item,response,True,1)["correct"])
        self.assertTrue(r.constrained(item,"<think>x</think>\n green\n",True,4)["correct"])
        self.assertFalse(r.constrained(item,"green",False,2)["correct"])
    def test_positions(self):
        self.assertEqual([k for k,x in enumerate(r.checks()[1]["arc"]) if not x["sensitivity"]],[46])
    def test_common(self):
        for k in self.report["arms"]:
            for task,v in self.report['arms'][k].items():
                item=v['groups']['all']
                self.assertEqual(item['correct'],item['empty_correct']+item['absent_correct']+item['nonempty_correct'])
if __name__=='__main__':unittest.main()
