"""Rebuild the 14,976 training rows for the follow-up without reading the output file.

Pass the eight unchanged V3C ingredient packs to --inputs. For a separate source
replay, pass the verified 13,023 rows from rebuild_sources.py to --prefix-file.
Choose a new --output path. The program uses Python 3.11 or 3.12 offline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CLEAN_SCRIPT = HERE.parents[2] / "pipeline" / "v3" / "rebuild_clean.py"
PREFIX_SHA256 = "21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587"
TRAIN_SHA256 = "a877212ee4a4f0de017db5e85d60ad053194a998d33f5eefa71d8f8731b7a496"


def require(value, label):
    if not value:
        raise ValueError(label)


def pin(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "digest mismatch for " + path.name)
    return data


def execute(script, *args):
    subprocess.run([sys.executable, "-I", "-B", "-S", str(script), *args],
                   stdout=subprocess.PIPE, check=True, timeout=240)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", type=Path, help="directory with eight .pack files")
    mode.add_argument("--prefix-file", type=Path, help="independently rebuilt 13,023 rows")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL file in an existing directory")
    args = parser.parse_args()
    require((3, 11) <= sys.version_info[:2] <= (3, 12), "use Python 3.11 or 3.12")
    require(not args.output.exists() and not args.output.is_symlink(), "choose a fresh output path")
    require(args.output.parent.is_dir(), "create the output directory first")
    plan = json.loads(pin(HERE / "preflight.json", "3201205ac2c30e1e671495e5f4ccbd5bc33d00f6a0c1aabfd5c1bfaa5a17bab4"))

    require(plan["original"] == PREFIX_SHA256 and plan["training"] == TRAIN_SHA256, "training plan")
    pin(HERE / "rehearsal.py", plan["generator"])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        before = args.prefix_file
        if before is None:
            pin(CLEAN_SCRIPT, "928c55f7622347446793e33243718d12abf9f64a67c903ff9cce372b0bb1ec92")
            before = root / "prefix.jsonl"
            execute(CLEAN_SCRIPT, "--inputs", args.inputs.resolve(), "--output", before)
        initial = pin(before, PREFIX_SHA256)
        require(initial.count(b"\n") == 13023, "clean split")
        temp = root / "extended.jsonl"
        execute(HERE / "rehearsal.py", "--clean", before, "--out", temp)
        data = pin(temp, TRAIN_SHA256)
        require(data.startswith(initial), "clean rows changed")
        require(hashlib.sha256(data[len(initial):]).hexdigest() == plan["suffix"], "practice rows changed")
        require(data.count(b"\n") == len(set(data.splitlines())) == plan["rows"] == 14976, "row count")
    with args.output.open("xb") as stream:
        stream.write(data)
    print(json.dumps({"rows": plan["rows"], "bytes": len(data), "sha256": TRAIN_SHA256}, sort_keys=True))


if __name__ == "__main__":
    main()
