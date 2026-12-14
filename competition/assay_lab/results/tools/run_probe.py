"""One local checkpoint, single GPU. Mock actions are never run. No model strings are retained."""
from pathlib import Path
import sys,os,json,time,hashlib,importlib.metadata as meta,argparse,collections
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from panel import need,digest,panel
from structural import observed,summarize

def render(tok,inputs,mode,kind):
    pack=[]
    for item in inputs:
        content=item['prompt' if kind=='json' else 'native']
        if kind=='required' and item['group']!='direct':
            content="Use exactly one available function to fulfill the following request. Do not answer it directly.\n"+content
        args={'tools':item['tools']}if kind!='json' else {}
        text=tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,
              add_generation_prompt=True,enable_thinking=mode=='on',**args)
        need((text.rfind('<think>')>text.rfind('</think>'))==(mode=='on'))
        need(('<tools>'in text)==(kind!='json') and content in text)
        ids=tok(text,add_special_tokens=False)['input_ids']
        need(2<len(ids)<32768-4096)
        pack.append(ids)
    return pack
def views(tok,ids):
    raw=tok.decode(list(ids),skip_special_tokens=False)
    plain=raw
    for sym in tok.all_special_tokens:
        if sym not in ['<think>','</think>']:plain=plain.replace(sym,'')
    # Strip the final transport terminator but preserve actual native call delimiters.
    tagged=raw.strip()
    for sym in dict.fromkeys([tok.eos_token,'<|im_end|>','<|endoftext|>']):
        if sym and tagged.endswith(sym):tagged=tagged[:-len(sym)].strip()
    return plain,tagged
def bits(y):return ''.join('1'if x['correct']else '0'for x in y)
def process(tok,inputs,pack,results,kind,mode):
    by=collections.defaultdict(list)
    for row,inp,output in zip(inputs,pack,results,strict=True):
        need(len(output.outputs)==1 and inp==output.prompt_token_ids)
        r=output.outputs[0]
        record=observed(row,kind,mode,*views(tok,r.token_ids),r.finish_reason)
        record.update(new_tokens=len(r.token_ids),prompt_tokens=len(inp))
        by[row['group']].append(record)
    return {k:{'success_bits':bits(v),'normalized_bits':''.join('1'if r['normalized_correct']else '0'for r in v),'observations':summarize(v)} for k,v in by.items()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    need(not args.out.exists() and args.model.is_dir())
    cohorts=panel()
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from vllm.inputs import TokensPrompt
    tok=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=True)
    report=dict(complete=False,protocol='call-2',batching=[96,160],panel=digest(cohorts),versions={
        k:meta.version(k)for k in ['torch','vllm','transformers']},stages={})
    packs={}
    for mode in ('off','on'):
        for kind in ('json','native','required'):
            packs[mode,kind]=[render(tok,rs,mode,kind) for rs in cohorts]
    model=LLM(model=str(args.model),tokenizer=str(args.model),tensor_parallel_size=1,
          dtype='bfloat16',max_model_len=32768,seed=20261213,gpu_memory_utilization=.9,
          mamba_ssm_cache_dtype='float32',enable_prefix_caching=True,trust_remote_code=True)
    def save():
        tmp=args.out.with_suffix('.part')
        tmp.write_text(json.dumps(report,allow_nan=False,sort_keys=True))
        os.replace(tmp,args.out)
    for (mode,kind),pack in packs.items():
        start=time.monotonic()
        limit=128 if mode=='off' else 4096
        params=SamplingParams(n=1,temperature=0.,top_p=1.,top_k=-1,max_tokens=limit)
        x=dict(inputs=digest(pack),limit=limit,results={})
        for group,ids in zip(cohorts,pack,strict=True):
            prompts=[TokensPrompt(prompt_token_ids=x)for x in ids]
            results=model.generate(prompts,[params]*len(ids),use_tqdm=False)
            x['results'].update(process(tok,group,ids,results,kind,mode))
            del results
        x['seconds']=round(time.monotonic()-start,3)
        report['stages'][mode+'_'+kind]=x
        save()
    report['complete']=True
    save()
if __name__=='__main__':main()
