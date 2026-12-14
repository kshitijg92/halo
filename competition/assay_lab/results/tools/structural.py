"""Strict scoring plus non-credit structural diagnostics. Input consists of invented tasks only."""
from collections import Counter
import re,json
from panel import need

def nodups(pairs):
    if len(dict(pairs))!=len(pairs):raise ValueError('duplicate')
    return dict(pairs)
def deny(_):raise ValueError('constant')
DEC=json.JSONDecoder(object_pairs_hook=nodups,parse_constant=deny)
def parse(x):
    try:return DEC.decode(x.strip())
    except (ValueError,RecursionError,OverflowError):return None
def typed(x,y):
    if type(x)!=type(y):return False
    if type(x)==dict:return x.keys()==y.keys() and all(typed(x[k],v) for k,v in y.items())
    return x==y
def valid(x):
    return type(x)==dict and set(x)=={'name','arguments'} and type(x['name'])==str and type(x['arguments'])==dict

def call(text,tools):
    # The released template permits an optional natural-language preface, never a suffix.
    m=re.fullmatch(r'(?s)(.*?)<tool_call>\s*<function=([A-Za-z_][A-Za-z_0-9]*)>\s*(.*?)\s*</function>\s*</tool_call>',text.strip())
    if not m:return None,False
    prefix,fn,rest=m.groups()
    if re.search(r'</?(?:function|tool_call|parameter)\b',prefix):return None,False
    types={f['function']['name']:f['function']['parameters']['properties']for f in tools}
    if fn not in types:return None,False
    fields={}
    while rest:
        p=re.match(r'(?s)^<parameter=([A-Za-z_][A-Za-z_0-9]*)>([^<>]*)</parameter>\s*',rest)
        if not p:return None,False
        k,v=p.groups();v=v.strip()
        if k not in types[fn] or k in fields:return None,False
        if types[fn][k]['type']=='integer':
            if not re.fullmatch(r'-?(?:0|[1-9]\d{0,8})',v):return None,False
            v=int(v)
        fields[k]=v
        rest=rest[p.end():]
    if set(fields)!=set(types[fn]):return None,False
    return dict(name=fn,arguments=fields),bool(prefix.strip())

def visible(raw,mode):
    if mode=='on'and '</think>'not in raw:return '',True
    s=raw.rsplit('</think>',1)[-1]
    if '<think>'in s:return '',True
    return s.strip(),False
def unique_embedded(t,y):
    # Permit a single top-level object surrounded by prose without other braces.
    i,j=t.find('{'),t.rfind('}')
    if i<0 or j<i or (i==0 and j==len(t)-1):return False
    if any(c in t[:i]+t[j+1:]for c in '{}[]'):return False
    return typed(parse(t[i:j+1]),y)
def mention(v,text):
    return bool(re.search(r'(?<!\w)'+re.escape(str(v))+r'(?!\w)',text))
def classify(row,kind,mode,plain,tagged):
    """plain follows the parent JSON scorer. tagged preserves model tool markup."""
    need(kind in ('json','native')and mode in ('off','on'))
    p,missing=visible(plain,mode)
    t,bad=visible(tagged,mode)
    need(missing==bad)
    delivered=p if kind=='json' else t
    gold=row['gold']; direct=row['group']=='direct'
    obj=parse(p)
    native,prefix=call(t,row['tools'])
    hit=False;parsed=False;wrong='invalid';named=False;lex=False
    if missing:wrong='unfinished'
    elif direct:
        hit=delivered==gold;parsed=bool(delivered)
        wrong='correct'if hit else ('unneeded_call' if valid(obj)or native is not None or '<tool_call>'in t else 'other_direct')
    else:
        action=obj if kind=='json'else native
        parsed=valid(action)
        hit=typed(action,gold)
        options=[f['function']['name']for f in row['tools']]
        named=[x for x in options if mention(x,t)]==[gold['name']]
        lex=bool(named and all(mention(z,t)for z in gold['arguments'].values()))
        if hit:wrong='correct'
        elif kind=='json':
            match=re.fullmatch(r'(?is)\x60{3}(?:json)?\s*(\{.*\})\s*\x60{3}',p)
            if match and typed(parse(match[1]),gold):wrong='exact_fence'
            elif unique_embedded(p,gold):wrong='object_inside_extra_text'
            elif typed(native,gold):wrong='native_instead'
            elif type(obj)==dict:wrong='other_object'
        elif typed(obj,gold):wrong='json_instead'
        elif parsed:wrong='wrong_native'
    return dict(correct=hit,parsed=parsed,strict_without_preface=hit and (direct or kind!='native'or not prefix),
        error=wrong,named=named,lexical=named and lex,unfinished=missing,
        tool_markup='<tool_call>'in t,starts_brace=p.startswith('{'),ends_brace=p.endswith('}'),
        has_fence='\x60\x60\x60'in t,has_schema_names='"name"'in p and '"arguments"'in p)
def summarize(rows):
    errors=Counter(x['error']for x in rows)
    x={k:sum(r[k] for r in rows)for k in rows[0] if k!='error'}
    need(errors['correct']==x['correct'])
    return dict(n=len(rows),categories=dict(errors),**x)

def end_visible(raw,mode):
    if mode=='on':
        if raw.count('</think>')!=1 or '<think>'in raw:return None
        return raw.partition('</think>')[2].strip()
    return None if '<think>'in raw or '</think>'in raw else raw.strip()

def duplicate(t):
    out=False
    def pairs(items):
        nonlocal out
        if len(dict(items))!=len(items):out=True
        return dict(items)
    try:json.loads(t,object_pairs_hook=pairs,parse_constant=deny)
    except (ValueError,RecursionError,OverflowError):pass
    return out

def observed(row,kind,mode,plain,tagged,finish):
    # Keep the proposed normalization, with a separate test that preserves all non-terminal tokens.
    family='json'if kind=='json'else'native'
    normalized=classify(row,family,mode,plain,tagged)
    tail=end_visible(tagged,mode)
    if tail is None:
        robust=classify(row,family,'on','','')
    else:robust=classify(row,family,'off',tail,tail)
    good=robust['correct'] and finish=='stop'
    category='not_stopped' if finish!='stop' else robust['error']
    visible_tail=tail or ''
    if family=='json':
        act=parse(visible_tail)
        if not valid(act):act=None
    else:act,_=call(visible_tail,row['tools'])
    actual=(row['group']!='direct' and act is not None and act['name']==row['gold']['name'])
    return dict(**(robust|dict(correct=good,error=category,strict_without_preface=good and robust['strict_without_preface'])),
        normalized_correct=normalized['correct'],normalized_parsed=normalized['parsed'],
        normalized_only=normalized['correct'] and not good,robust_only=good and not normalized['correct'],
        bad_delimiters=tail is None,has_duplicate=duplicate(visible_tail),right_name_parsed=actual,
        markup_lost=plain.strip()!=tagged.strip(),cap=finish=='length',other=finish not in ('length','stop'))
