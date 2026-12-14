"""[V3 W4 copy of assay_lab/v2/code/oracle.py, patched: replays each V3 episode's stored trajectory (oracle actions + verdict) through
the frozen engine via the shared episode loop (cases.run_episode) and reports the strict rate.]
Usage: python3 -I -B oracle.py EPISODES.jsonl [OUT.json]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # PORTABLE (path)
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import load_episodes, run_episode  # noqa: E402


def main(path, out=None):
    eps = load_episodes(path)
    res, bad = [], []
    for e in eps:
        traj = e["trajectory"]
        rec = run_episode(e["public"], lambda msgs, k: json.dumps(traj[k], ensure_ascii=False), e["hidden"])
        sc = rec["score"]
        res.append(sc["strict"])
        if not sc["strict"] or any(t["invalid"] for t in rec["turns"]):
            bad.append({"episode_id": e["episode_id"], "score": sc})
    o = {"file": str(path), "n": len(eps), "strict": sum(res), "bad": bad[:20], "n_bad": len(bad)}
    if out:
        Path(out).write_text(json.dumps(o, indent=1))
    print(json.dumps({k: v for k, v in o.items() if k != "bad"}))
    return o


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
