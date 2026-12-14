"""W7: sha256 of every file under the V3 builder/gate/wording folders (never v3/sealed/). Usage: snapshot.py OUT.json"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
import hashlib, json, os  # noqa: E401,E402
from pathlib import Path  # noqa: E402

DIRS = ["growth", "cp", "v2", "kill", "wording", "gate", "strings", "train", "envs", "ledger", "contract", "eval", "guard.py"]
out = {}
for d in DIRS:
    p = Path(V3) / d
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
    for f in files:
        rel = str(f.relative_to(V3))
        if rel.startswith(("sealed/", "eval/open/", "eval/w7/")) or "__pycache__" in rel:
            continue
        st = f.stat()
        out[rel] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "mtime": st.st_mtime, "size": st.st_size}
Path(sys.argv[1]).write_text(json.dumps(out))
print(json.dumps({"files": len(out)}))
