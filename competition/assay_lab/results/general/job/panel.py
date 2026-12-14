"""Fictional, read-only requests. This module defines no callable services."""
from __future__ import annotations
from collections import Counter
import random,re,json,hashlib
SEED=130926
def need(condition):
    if not condition:raise ValueError('unexpected fixture or output')
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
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


NEW=[('week_label','look up a week label for a given year and week',('year','integer'),('week','integer')),
     ('link_labels','associate the label on the left with the label on the right',('left','text'),('right','text')),
     ('read_caption','read a figure caption by figure number and document code',('figure','integer'),('document','text')),
     ('convert_length','express an integer number of meters in the requested output unit',('meters','integer'),('unit','text'))]
def schema(catalog):
    specs=[]
    for line in catalog.splitlines():
        m=re.fullmatch(r'([a-z_]+)\(([a-z_]+): (text|integer), ([a-z_]+): (text|integer)\) - (.+)',line)
        need(m)
        fn,x,tx,y,ty,desc=m.groups()
        def kind(t):return {'type':'string'if t=='text'else 'integer'}
        specs.append(dict(type='function',function=dict(name=fn,description=desc,parameters={
           'type':'object','properties':{x:kind(tx),y:kind(ty)},'required':[x,y]})))
    need(len({s['function']['name'] for s in specs})==len(specs)==4)
    return specs
def arrange(item,group):
    req=item['prompt'].split('\n\nRequest\n')[1]
    specs=schema(item['prompt'].split('\n\nAvailable functions\n')[1].split('\n\nRequest\n')[0])
    return dict(**item,native=req,tools=specs,group=group)
def panel():
    old=[arrange(row,'prior')for row in tool_cases()]
    fresh=[]
    rng=random.Random(2026121302)
    for i in range(160):
        names=[''.join(rng.sample('ACDFGHJKMPRSTVWX',4))+str(n)for n in rng.sample(range(11,90),3)]
        a,b,c=names
        year,week=rng.randint(2020,2050),rng.randint(2,48)
        fig=rng.randint(2,95)
        unit=['centimeters','kilometers','millimeters','inches'][i//4%4]
        meters=rng.randint(110,990)
        catalog='\n'.join(f"{fn}({x[0]}: {x[1]}, {y[0]}: {y[1]}) - {desc}" for fn,desc,x,y in rng.sample(NEW,4))
        direct=i>=128
        form=i%4
        if not direct:
            requests=[
              (f"Find the label for week {week} in {year}. The old sheet used week {week-1}.",year,week),
              (f"Associate the label {a} on the left with {b} on the right. {c} is retired.",a,b),
              (f"In document {b}, read the caption to figure {fig}. The index still points to document {a}.",fig,b),
              (f"Report {meters} meters in {unit}. The old note gave the wrong length of {meters+3} meters.",meters,unit)]
            req,u,v=requests[form]
            fn,_,x,y=NEW[form]
            gold=dict(name=fn,arguments={x[0]:u,y[0]:v})
            intro='Choose a single mock function for the request and supply its arguments. Do not call any service. Return only one JSON object with exactly the keys "name" (function name) and "arguments" (an object with both argument names and values). Use JSON numbers for integers. Preserve text exactly. No markdown.'
        else:
            word=''.join(rng.choices('BCDFGHJKLMNPRSTW',k=7))
            req=f'Repeat this word exactly without formatting or explanation. Return only the word.\n{word}'
            gold=word
            intro='If a mock function is needed, reply with one JSON object with the keys "name" and "arguments". If none applies, answer the request directly. Do not call any service.'
        prompt=intro+'\n\nAvailable functions\n'+catalog+'\n\nRequest\n'+req
        fresh.append(arrange(dict(prompt=prompt,gold=gold,form=form if not direct else 4),'direct' if direct else 'new'))
    rng.shuffle(fresh)
    check(old,fresh)
    return old,fresh
def check(old,new):
    rows=old+new
    need(len(rows)==len({r['native']for r in rows})==len({r['prompt']for r in rows})==256)
    need(Counter(r['group']for r in rows)=={'prior':96,'new':128,'direct':32})
    for r in rows:
        if r['group']=='direct':need(r['gold']==r['native'].splitlines()[-1]);continue
        fn=r['gold']['name'];args=r['gold']['arguments']
        specs={s['function']['name']:s['function']['parameters']for s in r['tools']}
        sp=specs[fn]
        need(set(args)==set(sp['properties'])==set(sp['required']) and len(args)==2)
        for k,v in args.items():
            need(type(v)=={'string':str,'integer':int}[sp['properties'][k]['type']])
            need(re.search(r'(?<!\w)'+re.escape(str(v))+r'(?!\w)',r['native']))
    for group,n in [('prior',24),('new',32)]:
        need(Counter(r['form']for r in rows if r['group']==group)=={i:n for i in range(4)})
if __name__=='__main__':print('256 checked. Panel SHA-256',digest(panel()))
