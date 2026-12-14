"""W4b ALMANAC: verify sha256 of the raw files against DOWNLOADS.tsv, print the data-fields file and the first CSV lines.
Read-only on assay_lab/sources/raw/nci_almanac/ (untrusted). Run: python3 -I -B peek.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import csv, hashlib, io, zipfile
from pathlib import Path

ROOT = Path("/workspace/participant/halo-assay-investigator")
RAW = ROOT / "assay_lab/sources/raw/nci_almanac"
DL = ROOT / "assay_lab/sources/DOWNLOADS.tsv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


expected = {}
for line in DL.read_text().splitlines():
    parts = line.split("\t")
    if len(parts) >= 5 and parts[1].startswith("nci_almanac/"):
        expected[parts[1].split("/", 1)[1]] = (parts[3], int(parts[2]), parts[0], parts[4])
for name, (h, size, t, url) in expected.items():
    p = RAW / name
    got = sha(p)
    print(name, "size", p.stat().st_size, "expected", size, "sha_ok", got == h)
    assert got == h and p.stat().st_size == size
print("---- ALMANAC_DataFields.txt (repr lines) ----")
for l in (RAW / "ALMANAC_DataFields.txt").read_text(errors="replace").splitlines():
    print(repr(l)[:300])
print("---- zip members ----")
with zipfile.ZipFile(RAW / "ComboDrugGrowth_Nov2017.zip") as z:
    for i in z.infolist():
        print(i.filename, i.file_size, i.compress_size)
    name = z.infolist()[0].filename
    with z.open(name) as f:
        t = io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="")
        r = csv.reader(t)
        for k, row in enumerate(r):
            print(row)
            if k >= 8:
                break
