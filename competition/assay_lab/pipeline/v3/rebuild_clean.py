"""Rebuild the 13,023-row Assay Lab training set offline from the shared training ingredients."""

import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
V3 = "assay_lab/v3/"
RENDERER = (
    "guard.py", "train/render_sft.py", "cp/sft_render.py", "tooluse_fix/v3t_common.py",
    "envs/_common.py", "envs/_engine.py", "envs/growth_adapter.py", "envs/cp_adapter.py",
    "envs/v2_adapter.py", "envs/kill_adapter.py",
)
FROZEN = (
    "overnight_assay/growth_stage0/growth.py", "overnight_assay/growth_stage0/model_dev.py",
    "assay_lab/v2/code/engine.py", "assay_lab/v2/kill/code/engine.py", "assay_lab/v2/kill/code/kengine.py",
    "assay_lab/modal/eval_v2sft.py", "assay_lab/cellpainting/code/env.py", "assay_lab/cellpainting/code/menu.py",
    "assay_lab/cellpainting/code/run_base.py", "submission/halo/competition/assay_lab/envs/cellpainting/env.py",
    "submission/halo/competition/assay_lab/envs/cellpainting/menu.py",
)
CODE_HASH = "3ee5133571e79e1220fb051083e63aa38dac5915bff42303ac398402eabdd96b"
INPUTS = {
    "cp.pack": ("e7306f4caacf72364a7cca94455f9e44df750b7fc58bf69cb2fc358e68173aed", 8963151),
    "growth.pack": ("20cccd5b3b8b4e26723c6ab07dd02248138c7d2b2cd43be5b06bcd04c9359e34", 4583946),
    "items_v3tr.pack": ("0b44b1a62c79ac5eac9303b889556857647af31790ce8315d3ecedb94328746e", 118030),
    "kill.pack": ("06ff434fb3911d9f0435a464280324ef7de7624a8f8e5cbf3d0b3141a159b652", 15720780),
    "outputs_v3tr.pack": ("1d23bb0a172ddc1d7df409545539a1783fa4764c2eef3f870d224011c5d12666", 6419460),
    "positions.pack": ("93fddfa359cce88fe9043ba1c931ada7fc818dcf74c2010d12afed1434ba1cc4", 4483),
    "tool_calls.pack": ("d527e030263c432f42d4e75fef3c651130d99e805a0e511da2be182a078fd668", 5791191),
    "v2.pack": ("d9721b8739718d95eb816f573c8f33cb2f31776b530ad7107d736409622c8616", 45558645),
}
EPISODES = {"growth": 2136, "cp": 1200, "v2": 1280, "kill": 600}
ROWS = {"growth": 5199, "cp": 3951, "v2": 1280, "kill": 600}
SEED = 20261202
OUTPUT_HASH = "21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587"


def _check(test, msg):
    if not test:
        raise ValueError(msg)


def _read(path):
    _check(path.is_file() and not path.is_symlink(), f"Expected a regular file at {path}")
    return path.read_bytes()


def _unpack(inputs, key):
    name = key + ".pack"
    digest, length = INPUTS[name]
    blob = _read(inputs / name)
    _check(hashlib.sha256(blob).hexdigest() == digest, f"Unexpected bytes in {name}")
    data = gzip.decompress(blob)
    _check(len(data) == length, f"Unexpected unpacked length for {name}")
    return data


def _stage(work, inputs):
    # The renderer uses the same relative imports as the archived builders.
    tree = hashlib.sha256()
    for prefix, files in (("code", [V3 + p for p in RENDERER]), ("inputs_bundle/files", FROZEN)):
        for rel in files:
            data = _read(HERE / "portable" / prefix / rel)
            tree.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    _check(tree.hexdigest() == CODE_HASH, "Renderer or scoring code changed")
    data_dir = work / V3 / "cp/work/data"
    data_dir.mkdir(parents=True)
    for name in ("items_v3tr.jsonl", "outputs_v3tr.json"):
        (data_dir / name).write_bytes(_unpack(inputs, Path(name).stem))
    for family in EPISODES:
        (work / (family + ".jsonl")).write_bytes(_unpack(inputs, family))


def _replay(work):
    sys.path.insert(0, str(work / V3 / "train"))
    render = importlib.import_module("render_sft")
    rows = {}
    for family, n in EPISODES.items():
        lines, _, counts = render.render_family(family, work / (family + ".jsonl"), "multiturn", True, "train")
        _check((counts["episodes"], len(lines)) == (n, ROWS[family]), f"Unexpected replay counts for {family}")
        rows[family] = lines
    _check(render.guard.refusals() == 0, "Unexpected file access during replay")
    return rows


def _rehearse(work, inputs):
    sys.path.insert(0, str(work / V3 / "tooluse_fix"))
    tools = importlib.import_module("v3t_common")
    lines = []
    for raw in _unpack(inputs, "tool_calls").splitlines():
        record = json.loads(raw)
        prompt, query, reply = record["prompt"], record["query"], record["reply"]
        messages = tools.row_messages(tools.tools_block(prompt, query), query, reply)
        _check(tools.chat_jinja_render(messages) == prompt + reply + tools.END, "Tool prompt mismatch")
        lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
    _check(len(lines) == 1993, "Unexpected rehearsal count")
    return lines


def _mix(families, removed, calls):
    # Keep the seed and the original order of retained rows. Empty slots consume random draws only.
    rng = random.Random(SEED)
    keyed = []
    for index, (family, lines) in enumerate(families.items()):
        skip = set(removed[family])
        size = len(lines) + len(skip)
        _check(skip <= set(range(size)), "Invalid slot index")
        available = iter(lines)
        slots = [None if i in skip else next(available) for i in range(size)]
        order = list(range(size))
        rng.shuffle(order)
        for j, i in enumerate(order):
            keyed.append(((j + rng.random()) / size, index, slots[i]))
    ordered = iter(v for _, _, v in sorted(keyed, key=lambda x: x[:2]))
    rng = random.Random(SEED)
    count = len(keyed) + len(calls)
    call_slots = set(rng.sample(range(count), len(calls)))
    rng.shuffle(calls)
    tools = iter(calls)
    for i in range(count):
        line = next(tools) if i in call_slots else next(ordered)
        if line is not None:
            yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Training dataset's ingredients directory")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file outside the checkout")
    args = parser.parse_args()
    _check(__debug__, "Renderer checks require Python without -O")
    _check(sys.version_info >= (3, 10), "Use Python 3.10 or newer")
    _check(not args.output.exists() and not args.output.is_symlink(), "Choose an unused output filename")
    _check({p.name for p in args.inputs.glob("*.pack")} == set(INPUTS), "Incomplete or unexpected ingredient set")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as root:
        work = Path(root).resolve()
        _stage(work, args.inputs)
        families = _replay(work)
        tools = _rehearse(work, args.inputs)
        removed = json.loads(_unpack(args.inputs, "positions"))
        lines = list(_mix(families, removed, tools))
    _check(len(lines) == len(set(lines)) == 13023, "Unexpected row count or duplicates")
    data = ("\n".join(lines) + "\n").encode()
    _check(hashlib.sha256(data).hexdigest() == OUTPUT_HASH, "Training digest mismatch")
    with args.output.open("xb") as out:
        out.write(data)
    print(json.dumps({"episodes": sum(EPISODES.values()), "rows": len(lines), "sha256": OUTPUT_HASH}))


if __name__ == "__main__":
    main()
