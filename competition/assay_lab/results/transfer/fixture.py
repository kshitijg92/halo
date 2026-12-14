"""Transparent stress tests. No stored outputs, study materials or fitted prompts."""
from __future__ import annotations
from collections import Counter
import json, random, string, re, itertools
from pathlib import Path
P=Path(__file__).resolve().parent
SEED=130926
def need(cond):
    if not cond:raise ValueError("fixture check")
def table_cases():
    # Assign marker -> source, independently of the requested column and OCR hint.
    # Each one of 24 blocks contributes all 12 cells in the 2 x 2 x 3 table.
    rng=random.Random(SEED)
    result=[]
    source_phrases=[
        ("a new observation in this article","reproduced from a previous article"),
        ("reported here for the first time","taken from earlier work"),
        ("newly measured by these authors","quoted from a prior publication"),
        ("from measurements made for this report","reprinted from the authors' earlier paper"),
        ("an original result of this study","an observation adopted from the 2017 study"),
        ("a measurement first reported in the present paper","a value copied from the literature"),
    ]
    for b in range(24):
        current,prior=source_phrases[b%6]
        codes=rng.sample(range(11,98),4)
        marks=rng.sample('abcdefghjkmnpqrstu',4)
        val=rng.sample(range(11,98),4)
        targets=rng.sample(range(4),2)
        if b%2:val[targets[0]]=val[targets[1]]
        rest=[i for i in range(4) if i not in targets]
        order=rng.sample(range(4),4)
        values=[f"P{codes[i]} = {val[i]/10:.1f} [{marks[i]}]" for i in range(4)]
        labels={0:'CURRENT',1:'PRIOR'}
        for switch,target,hint in itertools.product(range(2),range(2),('EMPTY','CURRENT','PRIOR')):
            sides={targets[0]:switch,targets[1]:1-switch,rest[0]:0,rest[1]:1}
            key=targets[target]
            notes=[f"[{marks[i]}] {(current,prior)[sides[i]]}." for i in order]
            sep=' | ' if b%4 in (0,1) else '\n'
            join='\n' if b%4 in (0,2) else ' '
            content=(f"Table {b+1}. Growth scores for four cell profiles\n"+sep.join(values)+"\nNotes\n"+join.join(notes))
            prompt=("You are entering a table from a fictional biomedical paper. Decide where the requested number came from. "
                    "CURRENT means first reported in this paper. PRIOR means a result brought over from earlier work. "
                    "The note in brackets attached to the requested column is authoritative. The imported tag may be wrong.\n\n"
                    +content+f"\n\nRequested column: P{codes[key]}\nImported tag: {hint}\n"
                    "Return only CURRENT or PRIOR for the requested column.")
            gold=labels[sides[key]]
            result.append(dict(prompt=prompt,gold=gold,block=b,switch=switch,target=target,hint=hint,
                               condition='blank' if hint=='EMPTY' else 'aligned' if hint==gold else 'opposed'))
    rng.shuffle(result)
    return result
def table_script(prompt):
    target=prompt.partition("Requested column: ")[2].split()[0]
    mark=re.search(rf"\b{target} = \d+\.\d \[(.)\]",prompt)[1]
    note=re.search(rf"\[{mark}\] ([^\n.]+)\.",prompt.partition('\nNotes\n')[2])[1]
    return 'PRIOR' if re.search(r"previous|earlier|prior|2017|literature",note) else "CURRENT"

def text_cases():
    rng=random.Random(SEED+1)
    nouns=['caper','pearl','slate','timber','lilac','spruce','tulip','marble','silver','reed','moss','harbor',
           'signal','shell','dawn','river','sandal','globe','winter','cider','apple','atlas','spade','birch','flint','clay',
           'terra','honey','iris','amber','glade','teal','moon','ocean','wood','sun','lake','snow','rain','glass']
    rows=[]
    for i in range(96):
        words=rng.sample(nouns,6)
        which=i%4
        inp=' / '.join(words)
        if which==0:
            prompt=f"Keep only the words at positions 1, 3, and 5 (counting from 1) in this list. Use uppercase. Separate words with a single comma and no spaces.\n{inp}"
            ans=','.join(words[::2]).upper()
        elif which==1:
            prompt=f"Take the last three words of this list and write them in reverse order. One lowercase word per line. Omit all punctuation.\n{inp}"
            ans='\n'.join(words[-3:][::-1])
        elif which==2:
            prompt=f"Sort these words in alphabetical order. Give only the first and last in that order, lowercase, separated by a vertical bar with no spaces.\n{inp}"
            ans=min(words)+'|'+max(words)
        else:
            prompt=f"Make a code by taking the first letter of each word in order. Put the uppercase code in round brackets with no spaces.\n{inp}"
            ans='('+''.join(w[0].upper() for w in words)+')'
        rows.append(dict(prompt=prompt+'\nReturn just the requested text.',gold=ans,form=which))
    return rows

def tool_cases():
    rng=random.Random(SEED+2)
    schema=[('lookup_record','retrieve an entry',('catalog','text'),('row','integer')),
            ('filter_index','search a collection',('term','text'),('max_hits','integer')),
            ('format_sheet','render a worksheet',('name','text'),('page','integer')),
            ('compare_tags','compare two labels',('first','text'),('second','text'))]
    rows=[]
    for i in range(96):
        tags=[''.join(rng.sample('ACDEFGHJKLMNP',3))+str(j) for j in rng.sample(range(10,99),2)]
        a,b=tags
        n=rng.randint(4,79)
        sel=i%4
        chosen=schema[sel]
        catalog='\n'.join(f"{fn}({x[0]}: {x[1]}, {y[0]}: {y[1]}) - {desc}" for fn,desc,x,y in rng.sample(schema,4))
        request=[
            f"Fetch the entry at row {n} of catalog {a}. Ignore catalog {b}.",
            f"Search for {a}, returning at most {n} matches. Ignore {b}.",
            f"I need page {n} of the worksheet named {a}. The earlier page was {n-1}.",
            f"Compare {a} with {b}, in that order. Ignore page {n}."
        ][sel]
        prompt=('Choose a single mock function for the request and supply its arguments. Do not call any service. '
                'Return only one JSON object with exactly the keys "name" (function name) and "arguments" '
                '(an object with both argument names and values). Use JSON numbers for integers. '
                'Preserve text exactly. No markdown.\n\nAvailable functions\n'+catalog+'\n\nRequest\n'+request)
        gold={'name':chosen[0],'arguments':{chosen[2][0]:a,chosen[3][0]:b if sel==3 else n}}
        rows.append(dict(prompt=prompt,gold=gold,form=sel))
    return rows

def read_tasks():
    return {**{k:json.loads((P/(k+'.json')).read_bytes()) for k in ('arc','mmlu','gsm8k')},
            'instruction':text_cases(),'tool':tool_cases(),'table':table_cases()}
def parse_json(text):
    def nodups(pairs):
        if len(dict(pairs))!=len(pairs):raise ValueError()
        return dict(pairs)
    try:
        x=json.loads(text,object_pairs_hook=nodups)
        return x if type(x)==dict else None
    except (ValueError,TypeError,RecursionError):return None
def score_ours(k,item,answer):
    ans=answer.strip()
    if k=='tool':
        obj=parse_json(ans)
        valid=(type(obj)==dict and set(obj)=={'name','arguments'} and type(obj.get('name'))==str
               and type(obj.get('arguments'))==dict)
        correct=valid and obj==item['gold'] and all(type(v)==type(item['gold']['arguments'][k]) for k,v in obj['arguments'].items())
        return dict(correct=correct,strict=correct,parsed=valid)
    if k=='table':
        return dict(correct=ans==item['gold'],strict=ans==item['gold'],parsed=ans in ('CURRENT','PRIOR'))
    need(k=='instruction')
    return dict(correct=ans==item['gold'],strict=ans==item['gold'],parsed=bool(ans))

def validate(tasks):
    need(list(tasks)==['arc','mmlu','gsm8k','instruction','tool','table'])
    for k,rows in tasks.items():
        need(len(rows)==len({r['prompt'] for r in rows})==(288 if k=='table' else 96))
        if k in ('arc','mmlu','gsm8k'):continue
        for row in rows:
            if k=='table':need(table_script(row['prompt'])==row['gold'])
            ans=json.dumps(row['gold']) if k=='tool' else row['gold']
            need(score_ours(k,row,ans)['strict'] and not score_ours(k,row,ans+'!')['correct'])
    t=tasks['table']
    need(Counter(r['condition'] for r in t)=={'opposed':96,'aligned':96,'blank':96})
    need(len({(r['block'],r['target'],r['switch'],r['hint']) for r in t})==288)
    for i in range(24):
        for target,hint in itertools.product(range(2),('CURRENT','PRIOR','EMPTY')):
            a,b=[r for r in t if r['block']==i and r['target']==target and r['hint']==hint]
            # Footnote swaps preserve the multiset and the table, target and hint verbatim.
            def words(r):return Counter(re.findall(r"\w+|[^\w\s]",r['prompt']))
            need(a['gold']!=b['gold'] and words(a)==words(b))
            x,y=[s['prompt'].split('\nNotes\n') for s in (a,b)]
            need(x[0]==y[0] and x[1].partition('\n\nRequested')[2]==y[1].partition('\n\nRequested')[2])
    return True
if __name__=='__main__':print(validate(read_tasks()))
