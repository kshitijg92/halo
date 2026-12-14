"""corpus2: hash pins. Stdlib only.
  python3 -I -B code/hashes.py pins    -> extract/RUN_PINS.sha256 (sha256sum -c format, paths relative to corpus2): the request files,
                                          the run/parse scripts and every upstream file they import at run time
  python3 -I -B code/hashes.py all     -> HASHES.txt: every file under corpus2 except fulltext/xml/*, search/raw/*, downloads/*
                                          (listed as directory digests: count + sha256 of the sorted 'sha256  name' lines), with
                                          bytes and mtime (from the file), header time from `date`"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

C2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2")
PINS = ["extract/requests.req.jsonl", "extract/requests_epmc.req.jsonl", "extract/smoke.req.jsonl", "extract/run_extract.sh", "code/nebius_corpus2_modal.py",
        "code/extract_loop.py", "code/parse_claims2.py", "code/common2.py", "lexicon/cell_lexicon.json", "units.jsonl",
        "units/papers.jsonl", "../casestudy/code/claims.py", "../casestudy/code/aliases.py", "../casestudy/code/csguard.py",
        "../casestudy/code/textutil.py", "../casestudy/code/make_extract_reqs.py"]
FOREIGN = {"fulltext/NCBI_FETCH_NOTE.md", "fulltext/ncbi_fetch.py", "fulltext/ncbi_ledger.jsonl"}
BULK = ["fulltext/xml", "search/raw", "downloads/cellosaurus"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def date():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


def mtime(p):
    return subprocess.run(["date", "-r", str(p), "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


def main():
    mode = sys.argv[1]
    os.chdir(C2)
    if mode == "pins":
        lines = [f"{sha(p)}  {p}" for p in PINS]
        Path("extract/RUN_PINS.sha256").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    out = [f"# corpus2 HASHES (sha256, bytes, file mtime, path). Written {date()} (`date`).",
           "# Bulk download folders are listed as digests: n files, sha256 over the sorted 'sha256  name' lines."]
    man = [x.split("\t") for x in Path("fulltext/MANIFEST.tsv").read_text().splitlines() if x.strip() and not x.startswith("#")]
    dig = hashlib.sha256("".join(f"{sh}  {pid}.xml\n" for pid, sh, *_ in man).encode()).hexdigest()
    out.append(f"{dig}  {sum(int(x[2]) for x in man):>12}  {date()}  fulltext/xml/  [manifest digest: {len(man)} XMLs listed in "
               f"fulltext/MANIFEST.tsv; files on disk beyond the manifest are not part of this hand-back]")
    for d in BULK[1:]:
        fs = sorted(p for p in Path(d).iterdir() if p.is_file())
        dig = hashlib.sha256("".join(f"{sha(p)}  {p.name}\n" for p in fs).encode()).hexdigest()
        out.append(f"{dig}  {sum(p.stat().st_size for p in fs):>12}  {date()}  {d}/  [directory digest, {len(fs)} files]")
    for p in sorted(Path(".").rglob("*")):
        if not p.is_file() or any(str(p).startswith(d + "/") for d in BULK) or p.name == "HASHES.txt" or "__pycache__" in str(p):
            continue
        tag = "  [FOREIGN: written by a process outside this lane; never run or edited by it]" if str(p) in FOREIGN else ""
        out.append(f"{sha(p)}  {p.stat().st_size:>12}  {mtime(p)}  {p}{tag}")
    Path("HASHES.txt").write_text("\n".join(out) + "\n")
    print(len(out) - 2, "entries")


if __name__ == "__main__":
    main()
