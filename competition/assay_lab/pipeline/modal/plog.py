"""Append one progress line {"time","phase","status","detail"} to assay_lab/modal/progress.jsonl."""
import json, sys, datetime
from pathlib import Path
P = Path(__file__).resolve().parent / "progress.jsonl"
def log(phase, status, detail=""):
    t = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    with open(P, "a") as f:
        f.write(json.dumps({"time": t, "phase": phase, "status": status, "detail": detail}) + "\n")
if __name__ == "__main__":
    log(sys.argv[1], sys.argv[2], " ".join(sys.argv[3:]))
