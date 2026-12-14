"""Rebuild omitted benchmark fixtures from local public sources for this optional comparison.

No model, network or reply logs. Put parquet files in <repo with / replaced by __>/<relative path>
under --parquets, and supply the BFCL gh_data directory under --bfcl. Requires pyarrow.
"""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent

def require(v,why):
    if not v:raise ValueError(why)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def recover(parquets,bfcl):
    folders={'qbridge':HERE/'fresh/job','qverify':HERE/'repeat/job','qlogic':HERE/'rules/job'}
    arc=json.loads((folders['qbridge']/'sources.json').read_bytes())['sources']['arc']
    source=parquets/arc['repo'].replace('/','__')/arc['file']
    require(source.is_file() and digest(source)==arc['sha256'],'pinned ARC source')
    missing={}
    hashes={}
    for tag,folder in folders.items():
        require(folder.is_dir() and folder.resolve()==folder,'job location')
        manifest=json.loads((folder/'manifest.json').read_bytes())['files']
        name='arc.json' if tag=='qlogic' else 'questions.json'
        target=folder/name
        for item,expected in manifest.items():
            p=folder/item
            require(p.resolve()==p and p.parent==folder and not p.is_symlink(),'file layout')
            if p==target and not p.exists():
                missing[tag]=p
            else:require(p.is_file() and digest(p)==expected,'unexpected file contents '+item)
        hashes[tag]=manifest[name]
    # Use fresh paths. Existing inputs are never replaced, even on failure.
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        tmp=Path(scratch)
        prepared={}
        for tag,target in missing.items():
            out=tmp/tag
            wd=folders[tag]
            if tag=='qbridge':
                cmd=['new_draw.py','--parquets',str(parquets),'--out',str(out)]
            elif tag=='qverify':
                cmd=['recover.py','--parquets',str(parquets),'--bfcl',str(bfcl),'--out',str(out)]
            else:
                wd=HERE.parent/'contrast'
                cmd=['prepare_probe.py','--arc-parquet',str(source),'--out',str(out)]
                out=out/'arc.json'
            run=subprocess.run([sys.executable,'-I','-B',*cmd],cwd=wd,stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,timeout=180)
            require(run.returncode==0,'source reconstruction failed for '+tag)
            require(out.is_file() and digest(out)==hashes[tag],'payload hash '+tag)
            prepared[target]=out.read_bytes()
        for path,b in prepared.items():
            with path.open('xb') as f:f.write(b)
    return hashes
if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ('parquets','bfcl'):ap.add_argument('--'+flag,type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(recover(args.parquets.resolve(),args.bfcl.resolve()),sort_keys=True))

