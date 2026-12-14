import sys; sys.path.insert(0,'/workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/overlap')
import overlap_sets as O
sha,rows,decl,called=O.parse_rows()
ev={s:[f for it in O.load_items(s) for f in it['functions']] for s in O.ITEMS}
def run(evkey, rkey, ovf):
    en={s:{evkey(f['name']) for f in ev[s]} for s in ev}
    ns=[(i,n,d) for i,n,d in decl if '.' in n and (rkey(n) in en['main'] or rkey(n) in en['holdout'])]
    mo=sum(rkey(n) in en['main'] and rkey(n) not in en['holdout'] for _,n,_ in ns)
    ho=sum(rkey(n) in en['holdout'] and rkey(n) not in en['main'] for _,n,_ in ns)
    bo=len(ns)-mo-ho
    eds={}
    for s in ev:
        for f in ev[s]: eds.setdefault(evkey(f['name']),[]).append(f.get('description',''))
    half=sum(any(ovf(e,d)>=0.5 for e in eds[rkey(n)]) for _,n,d in ns)
    return len(ns),len({i for i,_,_ in ns}),mo,ho,bo,half
def jac(a,b):
    A,B=O.tokens(a),O.tokens(b); return len(A&B)/len(A|B) if A|B else 0
def frac_eval(a,b):
    A,B=O.tokens(a),O.tokens(b); return len(A&B)/len(A) if A else 0
def frac_reh(a,b):
    A,B=O.tokens(a),O.tokens(b); return len(A&B)/len(B) if B else 0
raw=lambda n:n.lower()
print('A2 norm both sides, min   ', run(O.norm,O.norm,O.overlap))
print('raw eval, last-seg reh, min', run(raw,O.norm,O.overlap))
for nm,f in [('jac',jac),('frac_eval',frac_eval),('frac_reh',frac_reh)]:
    print('raw eval', nm, run(raw,O.norm,f)); print('A2 names',nm,run(O.norm,O.norm,f))
print('--- AST only')
ev={s:[f for it in O.load_items(s) if it['category']!='irrelevance' for f in it['functions']] for s in O.ITEMS}
print('A2 names min', run(O.norm,O.norm,O.overlap), 'frac_eval', run(O.norm,O.norm,frac_eval))
ev={s:[f for it in O.load_items(s) for f in it['functions']] for s in O.ITEMS}
gt={s:{k.lower().split('.')[-1] for it in O.load_items(s) for g in (it.get('ground_truth') or []) for k in g} for s in O.ITEMS}
ev2={s:[f for f in ev[s] if O.norm(f['name']) in gt[s]] for s in ev}
ev=ev2; print('GT names only', run(O.norm,O.norm,O.overlap), run(O.norm,O.norm,frac_eval))
print('--- case-sensitive last segment, all items')
cs=lambda n:n.split('.')[-1]
print('cs min', run(cs,cs,O.overlap), 'cs jac', run(cs,cs,jac))
