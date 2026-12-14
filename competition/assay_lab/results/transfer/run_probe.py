"""Offline, token-only HF checkpoint checks. Scored outcomes only. One base OR one merged reader."""
from __future__ import annotations
from pathlib import Path
import sys,os,json,hashlib,runpy,time,collections,argparse,importlib.metadata,math
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import fixture
need=fixture.need
score=runpy.run_path(str(P/'parsers.py'))['score']
def digest(data):return hashlib.sha256(data).hexdigest()

def split_visible(text,opens):
    if opens and '</think>' not in text:return '',True
    tail=text.rsplit('</think>',1)[-1]
    if '<think>' in tail:return '',True
    return tail.strip(),False

def test(k,item,text,opens):
    answer,pending=split_visible(text,opens)
    if k in ('mmlu','arc','gsm8k'):
        sm=score('mmlu' if k=='arc' else k,item,answer)
    else:sm=fixture.score_ours(k,item,answer)
    return {k:bool(sm[k]) and not pending for k in ('correct','strict','parsed')}|{'unclosed':pending}

def validate(tasks):
    fixture.validate(tasks)
    for k,rows in tasks.items():
        for row in rows:
            a=json.dumps(row['gold']) if k=='tool' else str(row['gold'])
            if k=='gsm8k':a='\\boxed{'+a+'}'
            need(test(k,row,a,False)['correct'])
            need(test(k,row,'draft</think>\n'+a,True)['correct'])
            need(not test(k,row,a,True)['correct'])
            need(not test(k,row,'<think>'+a,False)['correct'])
            need(not test(k,row,'',False)['correct'])
    need(fixture.parse_json('{"a":1,"a":1}') is None)
    return True

def render(tokenizer,tasks,thinking):
    from vllm.inputs import TokensPrompt
    pack=[]
    digest_in=hashlib.sha256()
    for k,rows in tasks.items():
        for i,row in enumerate(rows):
            t=tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,
                        add_generation_prompt=True,enable_thinking=thinking)
            opens=t.rfind('<think>')>t.rfind('</think>')
            need(opens==thinking)
            ids=tokenizer(t,add_special_tokens=False)['input_ids']
            need(1<len(ids)<32768-4096)
            digest_in.update(json.dumps(ids).encode()+b'\n')
            pack.append((k,i,TokensPrompt(prompt_token_ids=ids)))
    return pack,digest_in.hexdigest()

def local_write(out,summary):
    tmp=out.with_suffix('.next')
    tmp.write_text(json.dumps(summary,allow_nan=False,sort_keys=True))
    os.replace(tmp,out)
def boolean_bits(entries):
    return ''.join('1' if r else '0' for r in entries)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    tasks=fixture.read_tasks()
    validate(tasks)
    if args.self_test:
        print({k:len(v) for k,v in tasks.items()});return
    need(args.out and not args.out.exists() and args.model.is_dir())
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    tok=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=True)
    opts={'model':str(args.model),'tokenizer':str(args.model),'tensor_parallel_size':1,
          'dtype':'bfloat16','max_model_len':32768,'seed':20261213,'gpu_memory_utilization':.9,
          'mamba_ssm_cache_dtype':'float32','enable_prefix_caching':True,'trust_remote_code':True}
    packed={think:render(tok,tasks,think) for think in (False,True)}
    llm=LLM(**opts)
    record=dict(complete=False,protocol=1,reports={},versions={k:importlib.metadata.version(k)
                    for k in ('transformers','torch','vllm')})
    limits={'arc':48,'mmlu':48,'gsm8k':768,'instruction':128,'tool':128,'table':48}
    for enabled,mode in [(False,'off'),(True,'on')]:
        tic=time.monotonic()
        batch,hh=packed[enabled]
        params={k:SamplingParams(n=1,temperature=0.0,top_p=1.,top_k=-1,
                   max_tokens=4096 if enabled else mx) for k,mx in limits.items()}
        outputs=llm.generate([t for k,i,t in batch],[params[k] for k,i,t in batch],use_tqdm=False)
        table=collections.defaultdict(list)
        for (k,i,inp),res in zip(batch,outputs,strict=True):
            need(inp['prompt_token_ids']==res.prompt_token_ids and len(res.outputs)==1 and i==len(table[k]))
            y=res.outputs[0]
            raw=tok.decode(list(y.token_ids),skip_special_tokens=False)
            for token in tok.all_special_tokens:
                if token not in ('<think>','</think>'):raw=raw.replace(token,'')
            r=test(k,tasks[k][i],raw,enabled)
            r.update(cap=y.finish_reason=='length',other=y.finish_reason not in ('stop','length'),
                        new_tokens=len(y.token_ids),prompt_tokens=len(res.prompt_token_ids))
            table[k].append(r)
        outcome={'seconds':round(time.monotonic()-tic,3),'inputs':hh,'summary':{},'success_bits':{}}
        for k,rows in table.items():
            need(len(rows)==len(tasks[k]))
            outcome['summary'][k]={j:sum(x[j] for x in rows) for j in rows[0]}|{'n':len(rows)}
            outcome['success_bits'][k]=boolean_bits(x['correct'] for x in rows)
        record['reports'][mode]=outcome
        local_write(args.out,record)
    record['complete']=True
    local_write(args.out,record)
if __name__=='__main__':main()
