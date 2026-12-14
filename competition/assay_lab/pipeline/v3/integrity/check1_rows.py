"""Check 1: column-order-invariant raw-data-row overlap between V3 training episodes and held-out sets.

Row identity is built from each table's own schema (column dim + scale), never from column names or positions:
  growth-type rows (brca_long / brca_gr / brca_counts / brca_long_ho / brca_wide / mc_long / center1_long):
      ids = line (alias-canonical) | site | plate+well, agent, dose_uM (value / scale, 3 sig. fig.); replicate index ignored (builders
      renumber replicates after thinning); measures GR / count / ctrl / t0 at 4 sig. fig.
      wide rows are exploded per replicate column (one GR atom each).
  Cell Painting rows (cp_long / cp_qc): ids = plate barcode, imaging run, well; measure = activity. Treatment names are dropped (they are
      per-source pseudonyms, CMP-xxxxx); derived row/column/role cells are dropped.
  growth-family table rows (control c): line, agent, dose, endpoint count (+ density); the per-item 'ref' letter is dropped.
  CP-family acquisitions (control c): (plate barcode without A/B re-imaging suffix, source run, perturbation); plate-level check too.
A row is SHARED with a train item if any of its atoms agrees with a train atom on one of the projections
  full  = ids + every measure present,   gr = ids + GR,   cnt = ids + count  (cp: ids + activity)
(the projections make brca_gr-only and brca_counts-only tables comparable with brca_long). 'full' alone is reported as the strict count.

Usage: python3 -I -B check1_rows.py  -> integrity/check1_rows.json (+ check1_rows_items.jsonl, one line per held-out item)
Stdlib only. Read-only on every input; guarded (see _guard.py)."""
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

INTEG = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/integrity")
sys.path.insert(0, str(INTEG))
import _guard  # noqa: E402

_guard.install()
sys.dont_write_bytecode = True

ROOT = Path("/workspace/participant/halo-assay-investigator")
LAB = ROOT / "assay_lab"
V3 = LAB / "v3"
UNITS = json.loads((V3 / "ledger/units.json").read_text())
for f in sorted((V3 / "ledger/additions").glob("*.json")):
    a = json.loads(f.read_text())
    for sec in ("labs", "cp_barcodes", "brca_lines", "line_aliases"):
        UNITS.setdefault(sec, {}).update(a.get(sec, {}))
ALIAS = UNITS["line_aliases"]


def canon(s):
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def cline(s):
    return canon(ALIAS.get(s, s))


def sig(x, n):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if x != x or abs(x) == float("inf"):
        return None
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


# --------------------------------------------------------------------------------------------- atoms
MEAS = ("GR", "count", "ctrl", "t0", "activity", "density")
DROP_DIMS = {"rep", "pert", "role", "row", "col"}


def table_atoms(t):
    """t: {'schema': {...columns...}, 'rows': [list|dict]} -> list of rows, each a list of atom dicts {dim: normalised value}."""
    cols = t["schema"]["columns"]
    names = [c["name"] for c in cols]
    wide = t["schema"].get("layout") == "wide"
    out = []
    for r in t["rows"]:
        d = r if isinstance(r, dict) else dict(zip(names, r))
        base, grs = {}, []
        for c in cols:
            dim, v = c.get("dim"), d.get(c["name"])
            if dim in DROP_DIMS:
                continue
            if wide and dim == "GR":
                if v is not None:
                    grs.append(sig(v, 4))
                continue
            if dim == "dose":
                base["dose"] = sig(float(v) / float(c.get("scale", 1.0) or 1.0), 3) if v is not None else None
            elif dim == "line":
                base["line"] = cline(v)
            elif dim in ("site", "plate", "well", "agent", "imaging"):
                base[dim] = canon(v)
            elif dim in MEAS:
                base[dim] = sig(v, 4)
            else:
                raise ValueError(f"unknown dim {dim!r} in schema {t['schema'].get('name')}")
        out.append([dict(base, GR=g) for g in grs] if wide else [base])
    return out


GROWTH_HDR = {"cell_line": "line", "compound": "agent", "dose_uM": "dose", "replicate": "rep", "endpoint": "count", "density": "density",
              "ref": None}


def growth_atoms(table):
    hdr, rows = table[0], table[1:]
    for h in hdr:
        if h not in GROWTH_HDR:
            raise ValueError(f"unknown growth column {h}")
    out = []
    for r in rows:
        a = {}
        for h, v in zip(hdr, r):
            dim = GROWTH_HDR[h]
            if dim in (None, "rep"):
                continue
            a[dim] = cline(v) if dim == "line" else canon(v) if dim == "agent" else sig(v, 3) if dim == "dose" else sig(v, 4)
        out.append([a])
    return out


def strip_ab(b):
    b = str(b)
    return b[:-1] if b[-1:] in ("A", "B") and b[:-1].startswith("BR") and len(b) == 11 else b


def cp_family_atoms(item):
    """CP family item (items_v3*.jsonl) -> one atom per (acquisition, perturbation): the well profiles of that compound on that plate
    and imaging run. Not every item lists wells (trt_wells / neg_wells are optional), so the perturbation is the finest common unit;
    the plate-level check in main() covers DMSO wells."""
    out = []
    for a in item["acquisitions"]:
        run = a["source_key"].split(":")[-1]
        for p in item["perturbations"]:
            out.append([{"plate": canon(strip_ab(a["Assay_Plate_Barcode"])), "imaging": canon(run), "agent": canon(p)}])
    return out


ID_DIMS = ("line", "site", "plate", "well", "imaging", "agent", "dose")


def proj_keys(atom):
    """Projection keys of one atom (see module doc)."""
    ids = tuple((k, atom[k]) for k in ID_DIMS if k in atom)
    ms = {k: atom[k] for k in MEAS if atom.get(k) is not None}
    keys = []
    if ms:
        keys.append(("full",) + ids + tuple(sorted(ms.items())))
    for m in ("GR", "count", "activity"):
        if m in ms:
            keys.append((m,) + ids + ((m, ms[m]),))
    if not ms:  # CP-family acquisitions: identity only
        keys.append(("id",) + ids)
    if "site" in atom and "count" in ms:
        # multi-center rows are all MCF10A; growth-family tables carry the same rows as cell_line 'MCF10A-GM (<center>)' with no site
        # column, so also emit the site-free count key the growth rows use (line alias-canonicalises to MCF10A)
        keys.append(("count", ("line", "MCF10A"), ("agent", atom.get("agent")), ("dose", atom.get("dose")), ("count", ms["count"])))
    return keys


def row_keys(row_atoms):
    ks = set()
    for a in row_atoms:
        ks.update(proj_keys(a))
    return ks


def row_full_keys(row_atoms):
    return {k for a in row_atoms for k in proj_keys(a) if k[0] in ("full", "id")}


# --------------------------------------------------------------------------------------------- loaders
META = jl(V3 / "train/v3_sft.jsonl.meta.jsonl")
SFT_ROWS = Counter(m["episode_id"] for m in META)
TRAINED = defaultdict(set)
for m in META:
    TRAINED[m["family"]].add(m["episode_id"])

CP_ITEMS = {}
for p in (V3 / "cp/work/data/items_v3tr.jsonl", V3 / "cp/work/data/items_v3ho.jsonl"):
    for it in jl(p):
        CP_ITEMS[it["item_id"]] = it


def episode_table(fam, r):
    if fam == "kill":
        return table_atoms(r["table"]), r["table"]["schema"]["name"]
    if fam == "v2":
        return table_atoms(r["hidden"]["table"]), r["hidden"]["table"]["schema"]["name"]
    if fam == "growth":
        return growth_atoms(r["public"]["description"]["table"]), "growth_table"
    if fam == "cp":
        return cp_family_atoms(CP_ITEMS[r["hidden"]["item_id"]]), "cp_acquisitions"
    raise ValueError(fam)


def table_fingerprint(fam, r):
    if fam == "kill":
        return json.dumps(r["table"], sort_keys=True)
    if fam == "v2":
        return json.dumps(r["hidden"]["table"], sort_keys=True)
    if fam == "growth":
        return json.dumps(r["public"]["description"]["table"])
    return r["hidden"]["item_id"]


def episode_units(r):
    return [(u.get("type"), u.get("value"), u.get("lab")) for u in r.get("units", [])]


def load_train(fam):
    recs = jl(V3 / f"{fam}/train.jsonl")
    ids = {r["episode_id"] for r in recs}
    assert ids == TRAINED[fam], (fam, len(ids), len(TRAINED[fam]), len(ids ^ TRAINED[fam]))
    items = []
    for r in recs:
        atoms, sn = episode_table(fam, r)
        extra = {"mech": r.get("axes", {}).get("mechanic") or (r.get("hidden", {}).get("source")),
                 "rids": (r["table"].get("rids") if fam == "kill" else r["hidden"]["table"].get("rids") if fam == "v2" else None)}
        mc = [u["value"] for u in r.get("units", []) if u.get("type") == "lab" and str(u.get("value")).startswith("mc_center")]
        items.append({"id": f"v3train:{fam}:{r['episode_id']}", "eid": r["episode_id"], "fam": fam, "schema": sn, "rows": atoms,
                      "units": episode_units(r), "sft_rows": SFT_ROWS[r["episode_id"]],
                      "mc_site": canon("CENTER" + mc[0][-1]) if fam == "growth" and len(mc) == 1 else None, **extra})
    return items


def load_open(fam):
    """The open files hold two renders (train / eval wording) per source episode; each render has its own episode_id and the source
    ho_open episode id as pair_key (CP: the case is hidden.item_id). One held-out item per source case; the tables of its renders
    must be identical."""
    by = defaultdict(list)
    for r in jl(V3 / f"eval/open/{fam}.jsonl"):
        # CP: pair_key pairs an x/y item couple (two different cases), so the source case is hidden.item_id
        by[r["hidden"]["item_id"] if fam == "cp" else r["pair_key"]].append(r)
    items, mism = [], 0
    for pk, rs in by.items():
        fps = {table_fingerprint(fam, r) for r in rs}
        mism += len(fps) > 1
        atoms, sn = episode_table(fam, rs[0])
        items.append({"id": f"open_{fam}:{pk}", "eid": pk, "fam": fam, "schema": sn, "rows": atoms, "units": episode_units(rs[0]),
                      "renders": sorted(r.get("render") for r in rs)})
    return items, {"records": sum(len(v) for v in by.values()), "source_cases": len(by),
                   "renders_per_episode": dict(Counter(len(v) for v in by.values())), "tables_differ_across_renders": mism}


def load_dev(key, d):
    items = []
    for p in jl(d / "test_public.jsonl"):
        t = json.loads((d / "tables" / f"{p['case_id']}.json").read_text())
        cells = t.get("cells") or []
        row_rid = {}
        for c in cells:
            i, _, ref = c if isinstance(c, list) else (None, None, None)
            if i is not None:
                row_rid.setdefault(i, ref.split("|")[0])
        rids = t.get("rids") or [row_rid.get(i) for i in range(len(t["rows"]))]
        items.append({"id": f"{key}:{p['case_id']}", "fam": "dev", "schema": t["schema"]["name"], "rows": table_atoms(t), "rids": rids})
    return items


# --------------------------------------------------------------------------------------------- comparison
class TrainIndex:
    def __init__(self, items):
        self.items = items
        self.idx = defaultdict(set)
        self.full = defaultdict(set)
        for j, it in enumerate(items):
            for row in it["rows"]:
                for k in row_keys(row):
                    self.idx[k].add(j)
                for k in row_full_keys(row):
                    self.full[k].add(j)


def compare(ho, tix):
    """Per held-out item: n rows, rows shared with the union of train (any projection / strict full key), best single train partner."""
    n = len(ho["rows"])
    shared_any, shared_full, per_train = 0, 0, Counter()
    shared_rows = []
    for i, row in enumerate(ho["rows"]):
        hit = set()
        for k in row_keys(row):
            hit |= tix.idx.get(k, set())
        if hit:
            shared_any += 1
            shared_rows.append(i)
            for j in hit:
                per_train[j] += 1
        if any(tix.full.get(k) for k in row_full_keys(row)):
            shared_full += 1
    best = per_train.most_common(1)[0] if per_train else (None, 0)
    return {"id": ho["id"], "n_rows": n, "shared_rows": shared_any, "shared_rows_strict_full_key": shared_full,
            "frac_union": round(shared_any / n, 4) if n else 0.0,
            "best_train_partner": tix.items[best[0]]["id"] if best[0] is not None else None, "best_partner_shared_rows": best[1],
            "frac_best_partner": round(best[1] / n, 4) if n else 0.0, "n_train_partners_sharing": len(per_train),
            "_shared_rows": shared_rows, "_partners": per_train}


BINS = [("0", lambda f: f == 0), ("(0,0.1]", lambda f: 0 < f <= 0.1), ("(0.1,0.25]", lambda f: 0.1 < f <= 0.25),
        ("(0.25,0.5]", lambda f: 0.25 < f <= 0.5), ("(0.5,0.75]", lambda f: 0.5 < f <= 0.75), ("(0.75,1)", lambda f: 0.75 < f < 1),
        ("1.0", lambda f: f == 1)]


def summarise(res):
    out = {"n_items": len(res), "items_with_shared_row": sum(r["shared_rows"] > 0 for r in res),
           "items_with_shared_row_strict_full_key": sum(r["shared_rows_strict_full_key"] > 0 for r in res),
           "rows_total": sum(r["n_rows"] for r in res), "rows_shared": sum(r["shared_rows"] for r in res)}
    for fk in ("frac_union", "frac_best_partner"):
        fr = [r[fk] for r in res]
        pos = [f for f in fr if f > 0]
        out[f"dist_{fk}"] = {name: sum(t(f) for f in fr) for name, t in BINS}
        out[f"{fk}_among_shared"] = ({"median": round(statistics.median(pos), 4), "p90": round(sorted(pos)[int(0.9 * (len(pos) - 1))], 4),
                                     "max": max(pos), "mean": round(statistics.mean(pos), 4)} if pos else None)
    worst = sorted(res, key=lambda r: (-r["frac_union"], -r["shared_rows"], r["id"]))[:5]
    out["worst5"] = [{k: r[k] for k in ("id", "n_rows", "shared_rows", "frac_union", "best_train_partner", "best_partner_shared_rows",
                                        "frac_best_partner", "n_train_partners_sharing")} for r in worst if r["shared_rows"] > 0]
    return out


def kill_split(line):
    """assay_lab/v2/kill PREREG_KILL.md s.2: train if int(sha256('v2kill-2026-12-04|line|<name>')) % 2 == 0, else test."""
    return "kill_train" if int(hashlib.sha256(f"v2kill-2026-12-04|line|{line}".encode()).hexdigest(), 16) % 2 == 0 else "kill_test"


RAW_LINE = {}
for l in UNITS["brca_lines"]:
    RAW_LINE.setdefault(cline(l), l)


def unit_of(atom, item=None):
    """Source unit of one atom and its ledger label. Growth-family multi-center episodes carry their centre only as an episode lab unit
    (rows say 'MCF10A-GM (<centre>)'), so for them the item's mc lab is used."""
    if item is not None and item.get("mc_site") and atom.get("line") == "MCF10A":
        atom = {"site": item["mc_site"]}
    if "site" in atom:
        lab = {"CENTER2": "mc_center2", "CENTER3": "mc_center3", "CENTER4": "mc_center4", "CENTER5": "mc_center5"}.get(atom["site"], "?")
        return f"mc_site:{atom['site']}", UNITS["labs"].get(lab, "unknown")
    if "line" in atom:
        raw = RAW_LINE.get(atom["line"], atom["line"])
        return f"brca_line:{raw}", f"{UNITS['brca_lines'].get(raw, 'unknown')}|{kill_split(raw)}"
    if "plate" in atom and "imaging" in atom:
        b = next((k for k in UNITS["cp_barcodes"] if canon(k) == atom["plate"]), atom["plate"])
        return f"cp_plate:{b}", UNITS["cp_barcodes"].get(b, "unknown")
    return f"plate:{atom.get('plate')}", "center1"


def root_cause(ho_items, results, tix):
    units, blocks, partners_mech = Counter(), Counter(), Counter()
    for it, r in zip(ho_items, results):
        for i in r["_shared_rows"]:
            a = it["rows"][i][0]
            u, lab = unit_of(a)
            units[(u, lab)] += 1
            blocks[(u, a.get("agent"))] += 1
        for j in r["_partners"]:
            ti = tix.items[j]
            partners_mech[f"{ti['fam']}:{ti.get('mech')}:{ti['schema']}"] += 1
    return {"shared_rows_by_source_unit": {f"{u} [{lab}]": n for (u, lab), n in units.most_common()},
            "n_distinct_unit_agent_blocks": len(blocks),
            "train_partner_items_by_family_mechanic_schema": dict(partners_mech.most_common())}


# --------------------------------------------------------------------------------------------- validation
def validate(train, tix, dev_kill_by_id):
    v = {}
    # (1) Halo's two pairs
    byid = {it["id"]: it for it in train}
    for hid, tid, halo in (("kill_test_M3:k3te_024", "v3train:kill:6f58555fb5bb15800749b40a", 27),
                           ("kill_test_M4:k4te_011", "v3train:kill:5e900324b97f3fdb938d259e", 26)):
        ho, tr = dev_kill_by_id[hid], byid[tid]
        tk = set().union(*(row_keys(r) for r in tr["rows"]))
        n_sh = sum(bool(row_keys(r) & tk) for r in ho["rows"])
        v[f"{hid} vs {tid}"] = {"halo_shared_in_2000_char_cut": f"{halo} of 28", "shared_rows_full_table": n_sh, "n_rows": len(ho["rows"]),
                                "train_rows": len(tr["rows"])}
    # (2) column-shuffle self-match on 50 kill + 50 v2 train episodes
    rng = random.Random(7)
    ok = tot = 0
    for fam in ("kill", "v2"):
        recs = jl(V3 / f"{fam}/train.jsonl")
        for r in rng.sample(recs, 50):
            t = r["table"] if fam == "kill" else r["hidden"]["table"]
            cols = list(t["schema"]["columns"])
            names = [c["name"] for c in cols]
            rows = [r_ if isinstance(r_, dict) else dict(zip(names, r_)) for r_ in t["rows"]]
            perm = cols[:]
            rng.shuffle(perm)
            t2 = {"schema": dict(t["schema"], columns=perm), "rows": [[row[c["name"]] for c in perm] for row in rows]}
            a1, a2 = table_atoms(t), table_atoms(t2)
            k1 = [row_keys(x) for x in a1]
            k2 = [row_keys(x) for x in a2]
            tot += 1
            ok += k1 == k2
    v["column_shuffle_self_match"] = f"{ok}/{tot} tables give identical row keys after a random column permutation"
    return v


def rid_crosscheck(dev_items, results, tix):
    """kill dev and V3 kill train both draw from assay_lab/v2/data/canon_brca.json (kgen.BRCA_FILE), so rids are comparable there."""
    train_rids = set()
    for it in tix.items:
        if it["fam"] == "kill" and it.get("rids"):
            train_rids.update(x for x in it["rids"] if str(x).startswith("brca:"))
    agree = Counter()
    for it, r in zip(dev_items, results):
        sh = set(r["_shared_rows"])
        for i, rid in enumerate(it.get("rids") or []):
            if rid is None or not str(rid).startswith("brca:"):
                continue
            agree[(i in sh, rid in train_rids)] += 1
    return {f"value_shared={a}, rid_in_kill_train={b}": n for (a, b), n in sorted(agree.items())}


# --------------------------------------------------------------------------------------------- main
def fix_footprint(train_all, ho_sets):
    """Training episodes a split fix would remove, at three granularities, for the given held-out item sets."""
    ho_keys, ho_blocks, ho_units = set(), set(), set()
    for items in ho_sets:
        for it in items:
            for row in it["rows"]:
                ho_keys |= row_keys(row)
                a = row[0]
                u, _ = unit_of(a)
                ho_units.add(u)
                ho_blocks.add((u, a.get("agent")))
    out = {}
    for name, test in (("row_level (drop train episodes holding any held-out raw row)",
                        lambda row, it: bool(row_keys(row) & ho_keys)),
                       ("block_level (drop train episodes touching any (line|site|plate, agent) block seen in the held-out tables)",
                        lambda row, it: (unit_of(row[0], it)[0], row[0].get("agent")) in ho_blocks),
                       ("unit_level (drop train episodes touching any line|site|plate seen in the held-out tables)",
                        lambda row, it: unit_of(row[0], it)[0] in ho_units)):
        eps = Counter()
        rows = Counter()
        for it in train_all:
            if any(test(row, it) for row in it["rows"]):
                eps[it["fam"]] += 1
                rows[it["fam"]] += it["sft_rows"]
        out[name] = {"train_episodes": dict(eps), "train_episodes_total": sum(eps.values()), "sft_rows": dict(rows),
                     "sft_rows_total": sum(rows.values())}
    out["held_out_units"] = sorted(ho_units)
    out["held_out_unit_agent_blocks"] = len(ho_blocks)
    return out


def main():
    train = {fam: load_train(fam) for fam in ("kill", "v2", "growth", "cp")}
    tix = {fam: TrainIndex(items) for fam, items in train.items()}
    pooled = TrainIndex([it for fam in ("kill", "v2", "growth") for it in train[fam]])
    opens, open_meta = {}, {}
    for fam in ("kill", "v2", "growth", "cp"):
        opens[fam], open_meta[fam] = load_open(fam)
    dev = {}
    for m in ("M1", "M2", "M3", "M4"):
        dev[f"kill_test_{m}"] = load_dev(f"kill_test_{m}", LAB / f"v2/kill/items/{m}")
    dev["v2_test"] = load_dev("v2_test", LAB / "v2/pilot")
    dev["v2_ext"] = load_dev("v2_ext", LAB / "v2/sft/ext")

    report = {"inputs": {"train_episodes": {f: len(v) for f, v in train.items()},
                         "train_episode_ids_equal_sft_meta": True,
                         "open": open_meta, "dev": {k: len(v) for k, v in dev.items()},
                         "train_tables_by_schema": {f: dict(Counter(it["schema"] for it in v)) for f, v in train.items()}},
              "pairs": {}}
    items_out = []

    def run(pair, fam_train, ho_items, also_pooled=True):
        res = [compare(it, tix[fam_train]) for it in ho_items]
        s = summarise(res)
        s["root_cause"] = root_cause(ho_items, res, tix[fam_train])
        if also_pooled:
            resp = [compare(it, pooled) for it in ho_items]
            s["pooled_kill_v2_growth_train"] = {"items_with_shared_row": sum(r["shared_rows"] > 0 for r in resp),
                                                "rows_shared": sum(r["shared_rows"] for r in resp),
                                                "partners_by_family": dict(Counter(pooled.items[j]["fam"] for r in resp for j in r["_partners"]))}
        report["pairs"][pair] = s
        for r in res:
            items_out.append({"pair": pair, **{k: v for k, v in r.items() if not k.startswith("_")}})
        return res

    # (a) kill
    run("a1: V3 kill train vs V3 open kill", "kill", opens["kill"])
    kill_dev_items = [it for m in ("M1", "M2", "M3", "M4") for it in dev[f"kill_test_{m}"]]
    res_kd = run("a2: V3 kill train vs kill dev (M1-M4 test)", "kill", kill_dev_items)
    for m in ("M1", "M2", "M3", "M4"):
        run(f"a2.{m}: V3 kill train vs kill_test_{m}", "kill", dev[f"kill_test_{m}"], also_pooled=False)
    report["pairs"]["a2: V3 kill train vs kill dev (M1-M4 test)"]["rid_crosscheck"] = rid_crosscheck(kill_dev_items, res_kd, tix["kill"])
    # (b) v2
    run("b1: V3 v2 train vs V3 open v2", "v2", opens["v2"])
    run("b2: V3 v2 train vs v2_test (pilot)", "v2", dev["v2_test"])
    run("b3: V3 v2 train vs v2_ext", "v2", dev["v2_ext"])
    # (c) controls
    run("c1: V3 growth train vs V3 open growth", "growth", opens["growth"], also_pooled=False)
    run("c2: V3 CP train vs V3 open CP", "cp", opens["cp"], also_pooled=False)
    # extra control: growth dev sets (G1c dev files; byte-identical submission copies for regular/challenge) vs growth train
    for key, path in (("growth_dev_regular", ROOT / "submission/eval_data_dev/growth/dev/regular.jsonl"),
                      ("growth_dev_challenge", ROOT / "submission/eval_data_dev/growth/dev/challenge.jsonl"),
                      ("growth_paraphrase_dev", LAB / "growth_paraphrase_dev/data/dev/paraphrase.jsonl")):
        gd = [{"id": f"{key}:{p['case_id']}", "fam": "dev", "schema": "growth_table", "rows": growth_atoms(p["description"]["table"])}
              for p in jl(path)]
        run(f"c3: V3 growth train vs {key}", "growth", gd, also_pooled=False)
    cp_tr_plates = {a[0]["plate"] for it in train["cp"] for a in it["rows"]}
    cp_ho_plates = {a[0]["plate"] for it in opens["cp"] for a in it["rows"]}
    report["pairs"]["c2: V3 CP train vs V3 open CP"]["plate_level"] = {"train_plates": sorted(cp_tr_plates), "open_plates": sorted(cp_ho_plates),
                                                                       "shared_plates": sorted(cp_tr_plates & cp_ho_plates)}
    # identifier-free probe: the (count, ctrl, t0) measurement triple alone, vs pooled kill + v2 train (growth tables carry no triple),
    # to catch the same measurement shown under another line / site / plate name
    trip = lambda a: (a.get("count"), a.get("ctrl"), a.get("t0")) if all(a.get(k) is not None for k in ("count", "ctrl", "t0")) else None
    tr_trip = {trip(a) for fam in ("kill", "v2") for it in train[fam] for row in it["rows"] for a in row} - {None}
    probe = {}
    for name, items in (("open_kill", opens["kill"]), ("open_v2", opens["v2"]), ("kill_dev", kill_dev_items),
                        ("v2_test", dev["v2_test"]), ("v2_ext", dev["v2_ext"])):
        hit = [sum(1 for row in it["rows"] if any(trip(a) in tr_trip for a in row if trip(a))) for it in items]
        probe[name] = {"n_items": len(items), "items_with_triple_in_train": sum(h > 0 for h in hit), "rows": sum(hit),
                       "rows_with_triple": sum(1 for it in items for row in it["rows"] if any(trip(a) for a in row))}
    report["measurement_triple_probe"] = probe
    # within-train sanity: identical keys do occur inside each family's train (so a 0 is not a dead comparator)
    within = {}
    for fam in ("kill", "v2", "growth", "cp"):
        seen, dup_rows = Counter(), 0
        for it in train[fam]:
            ks = set().union(*(row_keys(r) for r in it["rows"])) if it["rows"] else set()
            for k in ks:
                seen[k] += 1
        within[fam] = {"distinct_keys": len(seen), "keys_in_2plus_train_items": sum(1 for v in seen.values() if v > 1)}
    report["validation"] = validate(train["kill"], tix["kill"], {it["id"]: it for it in kill_dev_items})
    report["validation"]["within_train_key_reuse"] = within

    # dev-line provenance: every BRCA line in the kill dev tables, with its V3 ledger label and v2-kill split
    lines = Counter()
    for it in kill_dev_items:
        for row in it["rows"]:
            if "line" in row[0]:
                lines[unit_of(row[0])] += 1
    report["kill_dev_brca_lines"] = {f"{u} [{lab}]": n for (u, lab), n in lines.most_common()}
    sites = Counter()
    for it in dev["v2_test"] + dev["v2_ext"]:
        for row in it["rows"]:
            sites[unit_of(row[0])] += 1
    report["v2_dev_units"] = {f"{u} [{lab}]": n for (u, lab), n in sites.most_common()}

    # fix footprints
    train_all = [it for fam in ("kill", "v2", "growth", "cp") for it in train[fam]]
    report["fix_footprint"] = {
        "kill_dev": fix_footprint(train_all, [kill_dev_items]),
        "v2_dev": fix_footprint(train_all, [dev["v2_test"], dev["v2_ext"]]),
        "kill_dev+v2_dev": fix_footprint(train_all, [kill_dev_items, dev["v2_test"], dev["v2_ext"]]),
    }
    report["guard_refusals"] = list(_guard.REFUSED)
    (INTEG / "check1_rows.json").write_text(json.dumps(report, indent=1, default=str))
    with open(INTEG / "check1_rows_items.jsonl", "w") as f:
        for r in items_out:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({p: {k: s[k] for k in ("n_items", "items_with_shared_row", "items_with_shared_row_strict_full_key", "rows_shared")}
                      for p, s in report["pairs"].items()}, indent=1))
    print(json.dumps(report["validation"], indent=1))


if __name__ == "__main__":
    main()
