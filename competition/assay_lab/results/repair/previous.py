"""Recheck the earlier V3C delivery failures using only aggregate pairs from the two reports."""
from pathlib import Path
import hashlib,json,sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paired_stats import origin,require,FIELDS

def report(p,pin):
    b=p.read_bytes()
    require(hashlib.sha256(b).hexdigest()==pin,'reference '+p.name)
    return json.loads(b)

def normalized(z,key,inverse=False):
    y=z[key]
    cells=[y[k] for k in ('both','losses','wins','neither')]
    return dict(n=y['n'],**dict(zip(FIELDS,reversed(cells) if inverse else cells)))

def earlier(root):
    general=report(root/'general/scores.json','5d91488525e224f44a8d28d0cf099454befce2cd53ad9d7fa74daf2e68c07194')
    contrast=report(root/'contrast/fresh_results.json','fb6d7b2a0dfd1e221e30a4014ea6b6d429edc4bef2fa578c6ec764a563f4a0ef')
    require(general['adapter_sha256']==contrast['adapter_sha256']=='21c9fabb349b04994bb063b503a9ed8ecc5b88bf8bccdd84ef088e9e053ae0f4','same V3C')
    results={'general':{},'contrast':{},'sum':{}}
    for task in ('arc_on','arc_off'):
        z=contrast['paired'][task]['arc']
        basic=dict(correct=normalized(z,'visible_correct'),parsed=normalized(z,'visible_unparsed',True),unclosed=normalized(z,'unclosed'))
        for name,stats,loader,metric in [
                ('general',general['paired'][task]['all'],lambda k:general['arms'][k][task]['groups']['all'],'correct'),
                ('contrast',basic,lambda k:contrast['arms'][k]['stages'][task]['aggregate'],'visible_correct')]:
            details=origin(stats)
            left,right=loader('base'),loader('V3C')
            require(left['n']==right['n']==details['n']==96,'items')
            require(left[metric]==details['both']+details['losses'] and right[metric]==details['both']+details['gains'],'success margins')
            require(stats['unclosed']['both']+stats['unclosed']['tuned_only']==right['unclosed'],'unclosed')
            require(right['unclosed_at_cap']<=right['at_cap'],'stop')
            lo,hi=details['to_state']['unclosed']
            details.update(base=left[metric],tuned=right[metric],unclosed=right['unclosed'],
                           unclosed_at_limit=right['unclosed_at_cap'],unclosed_at_eos=right['unclosed']-right['unclosed_at_cap'],
                           minimum_losses_unclosed_at_eos=max(0,lo-right['unclosed_at_cap']),
                           permissive_base=left['legacy_correct'],permissive_tuned=right['legacy_correct'])
            results[name][task]=details
        a,b=[results[k][task] for k in ('general','contrast')]
        totals={k:a[k]+b[k] for k in ('n','base','tuned','gains','losses','both','neither','unclosed','unclosed_at_limit','unclosed_at_eos',
                                       'minimum_losses_unclosed_at_eos','permissive_base','permissive_tuned')}
        totals['losses_unclosed']=[sum(x['to_state']['unclosed'][k] for x in (a,b)) for k in (0,1)]
        totals['gains_previously_parsed_wrong']=[sum(x['from_state']['parsed_wrong'][k] for x in (a,b)) for k in (0,1)]
        results['sum'][task]=totals
    return results

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=HERE.parent)
    print(json.dumps(earlier(ap.parse_args().results),sort_keys=True,indent=2,allow_nan=False))

