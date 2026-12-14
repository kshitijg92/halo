"""W4b ALMANAC: write sources_almanac/SOURCE_NOTE.json (licence, provenance, unrelatedness). URL, sha256, size and download
time are copied from assay_lab/sources/DOWNLOADS.tsv and re-verified against the files. Run: python3 -I -B source_note.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import hashlib, json, time
from pathlib import Path

ROOT = Path("/workspace/participant/halo-assay-investigator")
RAW = ROOT / "assay_lab/sources/raw/nci_almanac"
OUT = Path(__file__).resolve().parent / "SOURCE_NOTE.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = []
for line in (ROOT / "assay_lab/sources/DOWNLOADS.tsv").read_text().splitlines():
    t, rel, size, h, url = line.split("\t")[:5]
    if rel.startswith("nci_almanac/"):
        p = ROOT / "assay_lab/sources/raw" / rel
        got = sha(p)
        assert got == h and p.stat().st_size == int(size), rel
        files.append({"file": str(p), "url": url, "sha256": h, "bytes": int(size), "downloaded": t,
                      "sha256_reverified_by_W4b": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
note = {
    "source": "NCI-ALMANAC drug-combination growth screen, NCI Developmental Therapeutics Program (DTP); file ComboDrugGrowth_Nov2017",
    "landing_page": "https://wiki.nci.nih.gov/display/NCIDTPdata/NCI-ALMANAC",
    "licence": "No licence statement exists; it is US federal (NCI DTP) data.",
    "licence_evidence": "assay_lab/sources/SOURCES_V3.md section 1: no licence or terms statement on the wiki page, its attachments page, or the DTP pages found by search. W4b did not fetch anything.",
    "citation": "Holbeck et al. 2017 (as named in SOURCES_V3.md; not re-checked by W4b)",
    "files": files,
    "download_record": "assay_lab/sources/DOWNLOADS.tsv (downloaded by the coordinator; W4b downloaded nothing)",
    "handling": "Untrusted. Parsed only by scripts in assay_lab/v3/sources_almanac/ run as python3 -I -B, streaming the CSV from the zip with zipfile + csv; nothing extracted, nothing executed or written in the raw folder.",
    "what_is_not_in_the_files": ["drug names (NSC numbers only; ComboCompoundNames_small.txt was not downloaded)", "the names of the three screening labs (codes FF, FG, 1A only)",
                                 "the assay or dye behind the readings (the field document says 'mean optical density')", "exposure time"],
    "unrelated_to": {
        "sealed_growth_final_HMS_LINCS_20256_20257_20258": ("Unrelated at source level: a different programme (NCI DTP, not HMS LINCS), a different download "
            "(wiki.nci.nih.gov), different labs (FF, FG, 1A) and NCI-60 cell lines. This is a source-level statement: W4b opened no sealed file, so no "
            "data comparison was made. Disclosed name overlap: MCF7, MDA-MB-231 (here 'MDA-MB-231/ATCC') and HS 578T are also among the BRCA lines that "
            "D4 lists as shared with the growth final. They are used in ALMANAC training only and are excluded from the ALMANAC held-out site, as for "
            "every BRCA-trained line."),
        "cell_painting_data": ("Unrelated: CP is image-based morphology on JUMP Cell Painting plates with Broad compound ids; ALMANAC is a growth readout "
            "with NSC drug ids, and no CP file was opened. Disclosed overlap: A549 ('A549/ATCC') is an ALMANAC training line and also a CP cell line, in a "
            "different assay. Not checked: whether any NSC drug is also a CP compound (no names were downloaded); v2 compounds are 'shared' by ledger rule."),
        "multi_center_Center_1A": "ALMANAC screener code '1A' is unrelated to the multi-center study's banned 'Center 1A'.",
        "nci60_ledger_lab": ("The ledger lab 'nci60' (unassigned_until_W4) would be the same programme and cell-line panel. If NCI-60 data are ever added, "
            "check for shared screens and keep it out of training wherever it could carry ALMANAC's held-out lab 1A.")},
    "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "by": "W4b (agent-code:claude)",
}
OUT.write_text(json.dumps(note, indent=1))
print(json.dumps(note, indent=1)[:1500])
