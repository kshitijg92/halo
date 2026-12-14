"""Rebuild V3D inputs, verify rendered completion spans and stage a local training recipe.
Use a new directory, the released V3C data/train.jsonl and a pinned Qwen3-8B tokenizer.json.
The generated YAML uses a pinned base, local inputs, the checked template, and a new output path.
This script does not launch training or retrieve model weights.
"""
import argparse,json,sys,os,hashlib
from pathlib import Path
from collections import Counter
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
TRAIN=HERE/'training'
sys.path.insert(0,str(TRAIN))
import rehearsal
from rehearsal import sha,require
BASE='b968826d9c46dd6066d109eabc6255188de91218'

def pin(p,h):
    b=p.read_bytes()
    require(sha(b)==h,'unexpected digest for '+p.name)
    return b

def load_input(args):
    info=json.loads(pin(TRAIN/'preflight.json','3201205ac2c30e1e671495e5f4ccbd5bc33d00f6a0c1aabfd5c1bfaa5a17bab4'))
    pin(TRAIN/'rehearsal.py',info['generator'])
    old=pin(args.clean,info['original'])
    suffix,counts=rehearsal.build()
    data=old+suffix
    require(old.endswith(b'\n') and counts==info['counts'] and sha(suffix)==info['suffix'] and sha(data)==info['training'],'training bytes')
    old_template=pin(HERE.parents[1]/'envs/growth/chat.jinja','ff1dfe032d83b7d60d8cd1c57845c29146134e79ec76cda22b502b04593bd553')
    template=pin(TRAIN/'repair.jinja',info['template'])
    cfg=yaml.safe_load(pin(TRAIN/'v3d.yaml',info['recipe']))
    tok=Tokenizer.from_str(pin(args.tokenizer,info['tokenizer']).decode())
    pin(HERE/'design/AMENDMENT.md',info['amendment'])
    pin(HERE/'design/DECISION.md',info['plan'])
    return data,info,old_template,template,cfg,tok

def verify(data,info,empty_template,template,cfg,tok):
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    render=env.from_string(template.decode()).render
    previous=env.from_string(empty_template.decode()).render
    marker=tok.encode(cfg['assistant_message_template'],add_special_tokens=False).ids
    empty=tok.encode('<think>\n\n</think>\n\n',add_special_tokens=False).ids
    prev=tok.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False).ids
    require(marker==info['marker_ids'] and empty==info['delimiter_ids'] and marker+empty[1:]==prev,'tokenizer')
    rows=data.splitlines()
    require(len(rows)==len(set(rows))==info['rows']==14976 and len(rows)*2==16*info['steps']==16*1872,'line count')
    stats=[Counter(),Counter()]
    for i in range(0,len(rows),64):
        inputs=[json.loads(z)['messages'] for z in rows[i:i+64]]
        texts=[render(messages=msgs,add_generation_prompt=False) for msgs in inputs]
        batch=tok.encode_batch(texts,add_special_tokens=False)
        for j,(msgs,seq) in enumerate(zip(inputs,batch,strict=True)):
            ids=seq.ids
            source=i+j<13023
            s=stats[int(not source)]
            s['examples']+=1
            s['tokens']+=len(ids)
            s['max_tokens']=max(s['max_tokens'],len(ids))
            require(len(ids)<=cfg['max_length']==3072,'sequence length')
            ends=[k for k,x in enumerate(ids) if x==151645]
            starts=[k for k,x in enumerate(ids) if x==151644]
            if source:require(texts[j]==previous(messages=msgs,add_generation_prompt=False),'unchanged input')
            quoted=sum(m['content'].count('<|im_start|>') for m in msgs if m['role']=='user')
            require(len(ends)==len(starts)==len(msgs)+quoted,'boundaries')
            targets=[k for k in starts if ids[k:k+len(marker)]==marker]
            quoted_targets=[k for k in starts if ids[k:k+len(marker)-1]==marker[:-1] and k not in targets]
            s['quoted_turns_skipped']+=len(quoted_targets)
            s['quoted_examples']+=int(bool(quoted_targets))
            expected=[m['content'] for m in msgs if m['role']=='assistant']
            require(len(targets)==len(expected),'true targets')
            for start,ans in zip(targets,expected,strict=True):
                end=next(k for k in ends if k>start)
                portion=tok.decode(ids[start:end],skip_special_tokens=False)
                ref='<|im_start|>assistant\n'+('<think>\n\n</think>\n\n' if source else '')+ans
                require(portion==ref and portion.count('</think>')==1 and portion.split('</think>')[-1].strip(),'target')
                require((ids[start:start+len(prev)]==prev)==source,'opening')
                s['assistant_turns']+=1
                s['target_tokens_with_eos_and_marker']+=end+1-start
                s['pairs_of_delimiters']+=1
    require([dict(v) for v in stats]==[info['clean'],info['rehearsal']],'unexpected target or prompt totals')
    return stats

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('clean','tokenizer','out'):parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink(),'choose a new output folder')
    result=load_input(args)
    stats=verify(*result)
    data,info,_,_,cfg,_=result
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    cfg.update(model_revision=BASE,dataset=[str(root/'train.jsonl')],
               chat_template=str(TRAIN/'repair.jinja'),output_dir=str(root/'output'))
    for f,b in (('train.jsonl',data),('local.yaml',yaml.safe_dump(cfg,sort_keys=False).encode())):
        with (root/f).open('xb') as dest:dest.write(b)
    print(json.dumps(dict(rows=info['rows'],sha256=info['training'],stats=stats),sort_keys=True))

if __name__=='__main__':main()

