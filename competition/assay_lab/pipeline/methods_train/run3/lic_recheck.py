"""Independent licence re-check: for each paper in the 2b open-licence subset, read every <license> element of its PMC XML
(attributes + text + ali:license_ref) and flag any non-commercial / no-derivatives wording. Read-only."""
import json, re, sys
import xml.etree.ElementTree as ET
from collections import Counter
FT = "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/fulltext/xml/"
meta = [json.loads(l) for l in open(sys.argv[1])]
papers = sorted({m["paper"] for m in meta if m["licence"] in ("cc-by", "cc0")})
BAD = re.compile(r"by-nc|by-nd|non-?commercial|no-?deriv|noderiv|nc-nd|nc-sa", re.I)
flags, kinds, missing = [], Counter(), 0
for p in papers:
    try:
        root = ET.parse(FT + p + ".xml").getroot()
    except Exception as e:
        missing += 1; flags.append((p, "unreadable " + type(e).__name__)); continue
    lic = [el for el in root.iter() if el.tag.split("}")[-1] in ("license", "license_ref")]
    perm = [el for el in root.iter() if el.tag.split("}")[-1] == "permissions"]
    txt = " ".join(" ".join(list(el.attrib.values()) + ["".join(el.itertext())]) for el in lic)
    if not lic:
        kinds["no_license_element"] += 1
        txt = " ".join("".join(el.itertext()) for el in perm)
    hrefs = re.findall(r"creativecommons\.org/[a-z/]+[0-9.]*", txt)
    kinds[" ".join(sorted(set(hrefs)))[:80] or "no cc url"] += 1
    if BAD.search(txt):
        flags.append((p, BAD.search(txt).group(0), txt[:200].replace("\n", " ")))
print("papers checked", len(papers), "unreadable", missing)
for k, v in kinds.most_common(): print(f"  {v:4d}  {k}")
print("FLAGGED", len(flags))
for f in flags[:20]: print("  ", f)
