> Historical source survey, edited for release. The rights notes describe what we considered during development. For the actual recipe use [the source list](../v3/sources_clean.tsv) and [rebuild guide](../v3/REBUILD_SOURCES.md). No licence inference here grants redistribution rights.

# Assay Lab v3 sources: ranked shortlist of public assay tables with controls

Written by the source-scouting agent (Claude), Fri Dec 4 2026; Firecrawl calls 13:53–14:13 PST, file finished 14:21 PST (times from `date`). Scope: find public, tabular assay data with per-sample readouts and explicit controls, so the claim-auditing task can train on many labs, schemas, assay types and QC/plate layouts instead of one or two sources.

**How this was found.** Everything below came from Firecrawl, run from a Modal function (`assay-lab-fc-scout`) that mounts the secret `firecrawl-api`: web search, scrapes of landing pages, READMEs, licence pages and repository metadata APIs (`zenodo.org/api/records/<id>`, `api.figshare.com/v2/articles/<id>`), and Alexandria provider tools (Zenodo, Hugging Face, GEO). **250 Firecrawl credits used of the 1,500 budget** (measured from the team balance: 11,025 → 10,775). Modal: 9 short CPU runs, about 10 minutes of function time in total, cost under $0.02 (estimate from assumed per-second rates; see the end). Every call, with its credits, is in [`FIRECRAWL_LOG.md`](FIRECRAWL_LOG.md); raw responses are in `fc_raw/` (untrusted web content).

**No dataset file was downloaded.** Sizes, file names and licences come from landing pages and metadata APIs. Column lists come from READMEs, data dictionaries or field documents, each marked:
- **V** = read this session through Firecrawl (page or README named in "Evidence");
- **P** = from the earlier, unreviewed partner lane (`assay_lab/partners/PARTNER_OPTIONS.md`), not re-verified;
- **U** = unverified, to check on download.

**What we already have** (the baseline for "variety added"):
- HMS LINCS BRCA growth table (labsyspharm; GR, counts, control, time zero);
- MCF10A multi-center reproducibility (Niepel 2019; five centres, GR);
- Cell Painting CPJUMP1 / JUMP-MOA Stain2 dev plates (U2OS; re-imaged runs; DMSO wells);
- NCI-60 (approved, not downloaded).

That is two assay families, both mammalian cancer-cell responses, with one schema each.

**Verifier vocabulary used below:**
- v2 atoms (`assay_lab/v2/code/grammar.py`): LEVEL, CTRL_RATIO (column, time-zero net loss, or same-plate control rows), REPLICATE, TREND, CONSISTENCY, AT_LEAST_K, composed with AND/OR.
- Canonical records (`v2/code/sources.py`):
  - growth `{site, line, agent, dose_uM, rep, GR, count, ctrl, t0}`;
  - Cell Painting `{plate, imaging, well, pert, role, activity}`.
- Proposed new atoms are marked *new*:
  - QC_GATE: the plate or replicate must pass a stated control rule, otherwise the claim is unresolved;
  - FOLD_VS_BASELINE: counts against a plasmid or pDNA reference;
  - COMBO: the combination against single agents or an expected value;
  - KINETIC: time to a threshold, or area under the curve.

---

## Summary (ranked)

| # | Source | Assay type | Licence (as found) | Download for a first subset | Controls / baseline / QC fields | Ingest effort |
|---|---|---|---|---|---|---|
| 1 | NCI-ALMANAC combination screen (NCI DTP) | 2-drug growth inhibition, NCI-60 lines, several screening labs | Historical candidate only. No permission inferred from project sponsorship | 82 MB zip | Per-record test, vehicle-control and **time-zero** mean OD; screener lab; plate; study | Low |
| 2 | GDSC2 raw per-well data (Sanger) | Cell viability (CellTiter-Glo), 1536/384-well | **CC BY-NC-ND 4.0** (Sanger DepMap policy) | 117 MB zip | Per-well intensity; untreated, DMSO, blank, positive-control, seeding-control and unused-edge wells; plate barcode; layout ID | Moderate |
| 3 | PRISM Repurposing 20Q2 secondary screen (Broad) | Pooled barcoded viability (Luminex MFI), 8 doses | CC BY 4.0 | ≈ 210 MB (MFI + treatment info + pooling) | Vehicle (DMSO) and positive-control (MG-132, bortezomib) wells per detection plate; documented SSMD QC rule | Moderate |
| 4 | EU-OPENSCREEN bioactives Cell Painting | Image-based profiling, 4 imaging sites, 2 cell lines | CC BY 4.0 | 1.34 GB + 15 MB annotations | DMSO and control compounds per plate; replicates R1–R4 as separate plates; site | Moderate |
| 5 | Bacterial bioindicators growth curves (figshare) | Bacterial OD600 kinetics vs chemical pollutants | CC BY 4.0 | 33 MB (communities) or 356 MB (all) | DMSO solvent control; hourly reads 0–72 h (t0); 4 replicates; 96-well position | Low–moderate |
| 6 | DepMap Avana 20Q4 CRISPR read counts (Broad) | Pooled CRISPR knockout, sgRNA counts | CC BY 4.0 | ≈ 520 MB | pDNA reference per batch (baseline); replicates; `passes_QC`; essential / non-essential control genes; dropped guides | Moderate |
| 7 | Tox21 qHTS assay files (NCATS) | Reporter-gene assays (luciferase, β-lactamase) + counter-screens | No licence statement found; US federal programme | 7–29 MB per assay | Triplicate runs; orthogonal and counter-screen assays; curve classes (schema P/U) | Moderate |
| 8 | Gut bacteria shaking regimes (KU Leuven) | Anaerobic bacterial growth kinetics, 96-well | CC BY 4.0 | 2.4 MB | t0, endpoint, baseline-corrected AUC per well; paired static plate; replicate rows; **include/exclude status with reasons** | Low |
| 9 | JUMP cpg0016 (subset of sources/plates) | Cell Painting, 12 data-generating sources | CC0 1.0 | Per-plate files, size U | `Metadata_pert_type` negcon/poscon/empty; plate type; source; batch; microscope | Moderate–high |
| 10 | LINCS Cell Painting (cpg0004) | Cell Painting dose-response, A549 | CC0 1.0 (data) | Per-plate csv.gz, size U | DMSO per plate; 6 doses × 5 replicates; 2 batches | Moderate |
| 11 | gCSI GR data (Genentech) | Cell viability dose-response (normalised) | CC BY 4.0 (stated by ORCESTRA) | tsv.tar.gz, size U | Relative count vs DMSO; technical-replicate mean/sd; biological-replicate experiments | Low |
| 12 | Small-lab bundle from Zenodo (6 records) | CRISPR counts ×2, E. coli checkerboard, qPCR Cq, WST cytotoxicity, enzyme kinetics | CC BY 4.0 / CC0 | ≈ 1.3 MB total | Plasmid and vehicle baselines, blanks, DMSO, reference gene | ≈ 1–2 h each |

Why this order:
- **ALMANAC first.** Each record already carries our v1 growth triple (treated, vehicle control, time zero), so it plugs straight into the existing CTRL_RATIO and net-loss verifier. It adds combinations and several screening labs.
- **GDSC and PRISM next.** They bring true per-well, per-plate control structure and written QC rules.
- **Then new assay kingdoms and readouts:** bacterial kinetics, pooled CRISPR counts and reporter assays.
- **Then Cell Painting.** We already have one Cell Painting source, so more of it adds less.

**For harder mechanics** (the kill test found that the difficulty came from hidden rules, QC confounders and computing the statistic, not from new schemas):
- GDSC needs the statistic computed from raw intensities;
- PRISM and ALMANAC carry their QC and expected-value rules in documents;
- the gut-bacteria set has a real exclusion log.

---

## 1. NCI-ALMANAC combination screen (NCI Developmental Therapeutics Program)

- **Landing:** https://wiki.nci.nih.gov/display/NCIDTPdata/NCI-ALMANAC (browser: https://dtp.cancer.gov/ncialmanac)
- **Download:**
  - Data: `https://wiki.nci.nih.gov/download/attachments/338237347/ComboDrugGrowth_Nov2017.zip?version=1&modificationDate=1510057275000&api=v2`
  - Field documentation: `https://wiki.nci.nih.gov/download/attachments/338237347/ALMANAC_DataFields.txt?version=1&modificationDate=1513947309000&api=v2` (4 kB)
  - Compounds: `ComboCompoundNames_small.txt` and `ComboCompoundSet.sdf`, on the same page
- **Licence:** **no licence or terms statement** on the wiki page, its attachments page, or the DTP pages found by search. NCI DTP is a US federal programme, so the data are presumably a US-government work in the public domain. Cite Holbeck et al. 2017. *Status: explicit licence unverified.*
- **Size / format:** ComboDrugGrowth_Nov2017.zip, **81.98 MB** (attachments page, V). One CSV inside (U). Older versions are also listed: Oct2017 84.11 MB, ComboDrugGrowthData 100.42 MB, combodata 71.27 MB.
- **Schema (V, from ALMANAC_DataFields.txt):** one record per test condition, holding plate-level means:
  - identifiers: `ComboDrugSeq`, `Screener` ("identifier of lab that ran experiment"), `Study`, `TestDate`, `Plate`, `PanelNbr`, `CellNbr`, `Panel`, `Cellname`;
  - drug 1: `NSC1`, `Sample1`, `ConcIndex1` (1–3 = lowest/middle/highest concentration in the experiment), `Conc1`, `ConcUnit1` ('M' molar or 'u' µg/mL);
  - drug 2: the same fields with suffix 2;
  - readouts: `TestValue` (test mean OD), **`ControlValue` (vehicle-control mean OD)**, **`TZValue` (time-zero mean OD)**, `PercentGrowth` (uses time zero), `PercentGrowthNoTZ`;
  - combination scoring: `ExpectedGrowth` (rule documented in the same file), `Score`, `Valid`.
- **Controls / replicates / QC:**
  - vehicle control and time zero are given per record;
  - plate and screener are explicit, and single-agent records sit alongside combination records (the field doc defines ExpectedGrowth from the drugs "tested alone at the same concentration"; how a single-agent row is coded, e.g. blank NSC2, is U);
  - repeat tests across studies and plates (counts U).
- **Claim types → verifier:**
  - CTRL_RATIO ratio: `TestValue/ControlValue ≤ 0.5`;
  - CTRL_RATIO net loss: `TestValue < TZValue`, i.e. cytotoxic rather than cytostatic (exactly the v1 growth "loss" intent);
  - TREND over ConcIndex 1–3;
  - CONSISTENCY / AT_LEAST_K across Screener labs or plates;
  - *new* COMBO: the combination's growth against the better single agent at the same concentrations, joined on study, cell line, NSC and concentration;
  - ExpectedGrowth / Score as a rule stated in a protocol document: the score is ExpectedGrowth − PercentGrowth, with a branch for negative single-agent growth;
  - compute-the-statistic: recompute PercentGrowth from the OD triple.
- **Maps to the canonical growth record:** `site=Screener`, `line=Cellname`, `agent=NSC1[+NSC2]`, `dose_uM` (from M; 'u' needs molecular weight), `rep=Study/Plate`, `count=TestValue`, `ctrl=ControlValue`, `t0=TZValue`.
- **Variety added:**
  - a different lab network;
  - an OD (SRB-type) readout instead of cell counts;
  - a 2-D combination design;
  - NCI-60 lines.
- **Effort:** low, about 2–4 agent-hours (one documented CSV). Watch the unit mix (M vs µg/mL). Split by drug pair or cell line; the NCI-60 lines overlap the approved NCI-60 source.
- **Evidence:** search `w_almanac`, `w_almanac_zip`; scrapes `s_almanac_wiki`, `s_almanac_attach`, `s_almanac_fields`; `w_dtp_policy` (found no licence text).

## 2. GDSC2 raw per-well screening data (Wellcome Sanger Institute)

- **Landing:** https://cellmodelpassports.sanger.ac.uk/downloads (GDSC section). Raw-data description: https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC_Raw_Data_Description.pdf. The old cancerrxgene.org downloads page now redirects users here.
- **Download:**
  - GDSC2 raw: `https://cmp.cog.sanger.ac.uk/download/GDSC2_public_raw_data_27Oct23.zip` (**117.17 MB**)
  - GDSC1 raw (legacy): `https://cmp.cog.sanger.ac.uk/download/GDSC1_public_raw_data_27Oct23.zip` (63.34 MB)
  - fitted values: `GDSC1_fitted_dose_response_27Oct23.xlsx` (28.94 MB)
- **Licence:** the Cell Model Passports downloads page shows no terms text in our scrape. The nearest stated policy, and the one assumed to govern these zips (U), is the Sanger DepMap data-usage policy (https://depmap.sanger.ac.uk/documentation/data-usage-policy/, V) says the database "is licensed under the **Creative Commons Attribution-NonCommercial NoDerivatives 4.0** International Licence (CC BY-NC-ND 4.0)", and "Commercial use … is not permitted without prior consent."
  - ORCESTRA's GDSC2 PSet (Zenodo 3905481) quotes older Sanger terms: internal research and education, no resale.
  - The release excludes these data. The earlier survey did not establish redistribution rights.
- **Schema (V, from the PDF):** one row per well, or more when a well has several tags.
  - plate and run: `RESEARCH_PROJECT`, `BARCODE` (plate), `SCAN_ID`, `DATE_CREATED` (seeding), `SCAN_DATE`;
  - cell line: `CELL_ID`, `MASTER_CELL_ID`, `COSMIC_ID`, `CELL_LINE_NAME`, `SEEDING_DENSITY`;
  - layout and assay: `DRUGSET_ID` (plate layout), `ASSAY` (e.g. Glo = CellTiter-Glo), `DURATION` (days), `POSITION` (row-wise; 1536 or 384 wells);
  - treatment and readout: `TAG`, `DRUG_ID`, `CONC` (µM), `INTENSITY`.
- **Controls / replicates / QC (V, TAG table):**
  - treated wells: `Lx-Dy-S` (library drug x at dose y, where D1 is the maximum), anchors `A1-C` / `A1-S`, reference compound `R1-D1-S`;
  - control wells: `NC-0` (untreated), `NC-1` (DMSO), `PC-1` and `PC1-Dx-S` (positive controls), `B` (blank: media, no cells), `UN-USED` (no cells, usually edge wells), `SC` (seeding control at a multiple of the seeding density);
  - one drug can carry several L numbers on a plate, which gives replicate treatments;
  - only the QC-passing scan is published.
- **Claim types → verifier:**
  - CTRL_RATIO (rows kind): blank-subtracted intensity against same-plate NC-1 wells;
  - *new* QC_GATE: positive-control kill and NC/B separation (a Z′-style rule);
  - edge or `UN-USED` exclusion as a QC confounder;
  - TREND over D1..Dn;
  - REPLICATE across duplicate L tags or repeat plates;
  - compute-the-statistic: viability = (I − mean B)/(mean NC − mean B).
- **Maps to** a Cell Painting-like per-well record (`plate=BARCODE`, `well=POSITION`, `role` from TAG, `activity=INTENSITY`) plus growth fields (`line`, `agent`, `dose`).
- **Variety added:**
  - raw luminescence per well;
  - 1536-well plates;
  - the richest control taxonomy of any candidate;
  - a new lab;
  - explicit plate-layout IDs.
- **Effort:** moderate, about 4–6 h (tag parsing, wells with several rows, normalisation).
- **Evidence:** `w_gdsc_raw`, `w_gdsc_terms`; `s_gdsc_rawdesc`, `s_gdsc_bulk`, `s_cmp_downloads`, `s_sanger_usage`; Alexandria `a_zenrec_gdsc2`.

## 3. PRISM Repurposing 20Q2, secondary screen (Broad Institute)

- **Landing:** https://figshare.com/articles/dataset/PRISM_Repurposing_20Q2_Dataset/20564034 (also https://depmap.org/repurposing/)
- **Download** (figshare API, V):
  - `prism-repurposing-20q2-secondary-screen-mfi.csv`: https://ndownloader.figshare.com/files/36794562 (**192.49 MB**)
  - `…-secondary-screen-replicate-treatment-info.csv`: https://ndownloader.figshare.com/files/36794622 (16.13 MB)
  - `…-secondary-screen-pooling-info.csv`: https://ndownloader.figshare.com/files/36794610 (0.33 MB)
  - `…-secondary-screen-cell-line-info.csv`: https://ndownloader.figshare.com/files/36794589 (0.08 MB)
  - README: https://ndownloader.figshare.com/files/36794613
  - optional: `…-secondary-screen-logfold-change.csv` https://ndownloader.figshare.com/files/36794607 (308.48 MB)
  - The whole article is 1.1 GB.
- **Licence:** **CC BY 4.0** (figshare landing page, V). The figshare API returned a null licence field, so the landing page is the authority.
- **Schema (V, secondary README):**
  - MFI matrix: rows are cell lines (`ccle_name`) and control barcodes; columns are sample-replicate IDs (`column_name`).
  - Treatment info: `perturbation_type`, which is "positive_control" (MG-132 or bortezomib), "vehicle_control" (DMSO) or "experimental_treatment". Also `detection_plate` (one replicate of a compound plate), `compound_plate` and `well` (plus drug and dose columns, U).
  - Pooling: `detection_pool`, `minipool_id`, `pool_id`.
  - Design: 1,448 compounds × 489 lines, 8 doses, 4-fold dilution from 10 µM.
- **QC rules written in the README (V):**
  - remove outlier pools (|z| > 5 against wells in the same position);
  - remove cell-line–detection-plate pairs whose positive-vs-negative SSMD is > −2;
  - normalise to the control barcodes in the same well;
  - log2 fold change against vehicle wells on the same detection plate;
  - ComBat.
- **Claim types → verifier:**
  - CTRL_RATIO against same-detection-plate vehicle wells;
  - *new* QC_GATE using the README's SSMD rule (a rule in a protocol document);
  - REPLICATE across detection plates;
  - TREND over the 8 doses;
  - CONSISTENCY across pools.
- **Maps to** growth fields (`line`, `agent`, `dose`, `rep=detection_plate`, `count=MFI`, `ctrl`=vehicle median) plus plate, well and role.
- **Variety added:**
  - pooled barcoded readout;
  - many lines per well;
  - explicit positive and negative controls;
  - a published QC pipeline that claims can cite.
- **Effort:** moderate, about 4–6 h (wide matrices and joins).
- **Evidence:** `w_prism`; `s_fig_20564034`, `s_prism_landing`, `s_prism_sec_readme`, `s_prism_pri_readme`; Alexandria `a_hf_drugresp` (also found a CC BY 4.0 HF mirror, `Emulated-Inc/prism-drug-response-cold-start`; prefer the original).

## 4. EU-OPENSCREEN bioactive compounds, Cell Painting over multiple sites (Wolff et al. 2024/2025)

- **Landing:** https://zenodo.org/records/13309566 (DOI 10.5281/zenodo.13309566). Code: https://github.com/schmiedc/EU-OS_bioactives. Images: Cell Painting Gallery `cpg0036-EU-OS-bioactives`.
- **Download:**
  - `https://zenodo.org/api/records/13309566/files/Aggregated_Profiles.zip/content` (**1,339.5 MB**)
  - `…/Profile_Analysis.zip/content` (15.4 MB; the annotation files are here)
  - optional: `…/Suplementary_Material.zip/content` (22.0 MB)
  - skip `Profile_Analysis_Results.zip` (3,495 MB)
- **Licence:** **CC BY 4.0** (Zenodo record, read through Alexandria, V). The gallery images are CC0 1.0.
- **Schema (V, repository README):**
  - per-plate CSVs of per-well aggregated CellProfiler features, in folders by site (FMP, IMTM, MEDINA, USC) and cell line (U2OS, HepG2);
  - the file name encodes imaging date, cell line, concentration (10 µM), EU-OS plate ID (e.g. B1003) and replicate (R1–R4), as in `2023-07-20_HepG2_10uM_B1003_R3_CP_Profiles_Aggregated.csv`.
- **Controls:**
  - DMSO negative controls on each plate (V: the repository's normalisation is per plate "using the negative controls (i.e. DMSO)", mad_robustize) and control compounds (V: the README reports "cell numbers per control compound"; the exact list is U);
  - four replicates are separate plates.
- **Claim types → verifier:**
  - CONSISTENCY and AT_LEAST_K across 4 sites;
  - REPLICATE across physical replicate plates R1–R4 (the counterpart of our CPJUMP1 re-imaging trap, FM1);
  - FM4-style activity against the DMSO spread on the same plate;
  - cross-cell-line contrasts;
  - cell-count toxicity as a QC gate.
- **Maps to** the v2 Cell Painting record (`plate`, `imaging`→site, `well`, `pert`, `role`, `activity` = mean |robust z| vs DMSO, as in v2).
- **Variety added:**
  - 4 independent sites with different microscopes;
  - HepG2 as a second cell line;
  - a different compound library.
- **Effort:** moderate, about 3–5 h. A 1.34 GB zip; reuse the v2 activity metric.
- **Evidence:** `w_euos`; Alexandria `a_zenrec_euos`; `s_euos_gh` (controls, file naming, normalisation); `s_euos_biorxiv` (title and authors only; no control details in the scraped text).

## 5. Bacterial bioindicators growth curves (figshare, T. Smith, 2025)

- **Landing:** https://figshare.com/articles/dataset/Bacterial_bioindicators_growth_curves/28684982 (DOI 10.6084/m9.figshare.28684982.v1)
- **Download:**
  - `community-growth-curves.csv`: https://ndownloader.figshare.com/files/53285993 (32.61 MB)
  - `isolate-growth-curves.csv`: https://ndownloader.figshare.com/files/53285996 (340.27 MB)
  - all files: 355.6 MB
- **Licence:** **CC BY 4.0** (figshare landing page, V).
- **Schema (V, description):** bacterial isolates and communities grown with a suite of chemical pollutants, in **4 independent replicates**, with OD600 read **hourly for 72 h**. Growth is compared to the **DMSO** solvent control. The files hold:
  - time (h) and OD600;
  - strain taxonomy and provenance (isolates only);
  - chemical details;
  - location in 96-well plates.

  Exact column names, blanks and dose levels are U.
- **Claim types → verifier:**
  - CTRL_RATIO (OD against same-plate DMSO at time t);
  - net loss against t0 (first read);
  - TREND over time or dose;
  - REPLICATE across 4 replicates;
  - AT_LEAST_K across strains;
  - *new* KINETIC (time to an OD threshold; AUC).
- **Maps to** growth fields with `line=strain`, `agent=chemical`, `t0=OD at 0 h`, `ctrl=DMSO`, plus a time column.
- **Variety added:**
  - a new kingdom (environmental bacteria);
  - time series;
  - ecotoxicology rather than oncology;
  - plate positions.
- **Effort:** low–moderate, about 2–4 h. Start with the 33 MB community file.
- **Evidence:** search `w_bact_growth_r`; scrapes `s_fig_28684982`, `s_bactbio_landing`.

## 6. DepMap Avana 20Q4 CRISPR raw read counts (Broad Institute)

- **Landing:** https://figshare.com/articles/dataset/DepMap_20Q4_Public/13237076
- **Download** (figshare API, V):
  - `Achilles_raw_readcounts.csv`: https://ndownloader.figshare.com/files/25770044 (**513.41 MB**)
  - `Achilles_replicate_map.csv`: https://ndownloader.figshare.com/files/25770047 (0.08 MB)
  - `Achilles_guide_map.csv`: https://ndownloader.figshare.com/files/25494356 (4.02 MB)
  - `Achilles_dropped_guides.csv`: https://ndownloader.figshare.com/files/25494350 (0.19 MB)
  - `Achilles_common_essentials.csv`: https://ndownloader.figshare.com/files/25770002 (0.03 MB)
  - `nonessentials.csv`: https://ndownloader.figshare.com/files/25494437 (0.01 MB)
  - README: https://ndownloader.figshare.com/files/25797005
  - Skip `Achilles_logfold_change.csv` (2,474 MB); recompute it from counts.
- **Licence:** **CC BY 4.0** (figshare landing page, V).
- **Schema (V, README):**
  - `raw_readcounts`: rows are guides and columns are replicate and pDNA IDs (summed counts);
  - `replicate_map`: `replicate_ID`, `Broad_ID`, `pDNA_batch` ("which pDNA reference it should be compared with") and `passes_QC`;
  - `guide_map`: `sgrna`, `genome_alignment`, `gene`, `n_alignments`;
  - `dropped_guides`: guides with a `fail_reason`.
  - QC-failed replicates are in `Achilles_raw_readcounts_failures.csv` (513.41 MB, https://ndownloader.figshare.com/files/25770050, optional).
- **Controls:**
  - the pDNA reference is the baseline;
  - common-essential genes are positive controls (dropout expected);
  - non-essential genes are negative controls.
- **Claim types → verifier:**
  - *new* FOLD_VS_BASELINE (normalised log2 ratio against the matched pDNA batch ≤ −1);
  - REPLICATE across a line's replicates;
  - AT_LEAST_K over the guides of a gene;
  - *new* QC_GATE (`passes_QC`, essential-vs-non-essential separation);
  - dropped-guide exclusion.
- **Maps to** a new count record: `{line=Broad_ID, rep=replicate_ID, guide, gene, count, baseline=pDNA count, role=essential|nonessential|other, qc}`.
- **Variety added:**
  - pooled genetic screen;
  - sequencing counts;
  - a plasmid baseline instead of time-zero cells.
- **Effort:** moderate, about 4–6 h. Subset to about 20 lines; normalise reads per million.
- **Evidence:** `w_avana_raw`, `w_depmap_raw_r`; `s_fig_13237076`, `s_depmap20q4_landing`, `s_depmap20q4_readme`.

## 7. Tox21 quantitative HTS assay files (NCATS / NIEHS / EPA / FDA)

- **Landing:** https://tripod.nih.gov/tox/assays (assay list, cell line, and protocol PDF per assay). Also https://tripod.nih.gov/pubdata/.
- **Download** (directory listing, V): https://opendata.ncats.nih.gov/public/tox21/assay/data/
  - Example ER set:
    - `tox21-er-luc-bg1-4e2-agonist-p2.zip` (7.47 MB);
    - orthogonal readout `tox21-er-bla-agonist-p2.zip` (20.62 MB);
    - luciferase counter-screen `tox21-luc-biochem-p1.zip` (6.57 MB).
  - Others: AR-bla, AR-MDA-luc, AhR, aromatase, caspase-3, CAR, and more, at 2–29 MB each.
- **Licence:** **no licence statement found** on the tripod or tox21.gov pages read (`w_tox21_policy`). A US federal programme, so presumably public domain; cite Tox21. *Unverified.*
- **Schema (P, not re-verified; zip contents can't be scraped):** each zip holds:
  - per-replicate concentration-response data (set1–set3, curve class, AC50, efficacy);
  - an aggregated file (reproducibility call, artifact flags such as autofluorescence);
  - the protocol.

  Files join on `SAMPLE_ID` (≈10.5k samples). **Verify on download.**
- **Claim types → verifier:**
  - REPLICATE (k of 3 runs active);
  - orthogonal confirmation (luciferase vs β-lactamase);
  - counter-screen exclusion (luciferase inhibitors);
  - viability-multiplex QC_GATE;
  - AT_LEAST_K.
- **Variety added:**
  - reporter-gene assays;
  - counter-screen logic;
  - curve classes rather than raw counts;
  - a federal screening centre.
- **Effort:** moderate, about 4–6 h, plus checking the schema.
- **Evidence:** `w_tox21`, `w_tox21_assaydata`, `w_tox21_columns` (no schema found), `w_tox21_policy`; `s_tox21_assays`, `s_tox21_pubdata`, `s_tox21_datadir`.

## 8. Shaking regimes and human gut bacteria growth (Faust lab, KU Leuven, 2026)

- **Landing:** https://zenodo.org/records/23215813. Code: https://github.com/msysbio/shaking-regime-gut-bacteria
- **Download:** `https://zenodo.org/api/records/23215813/files/<name>/content` for:
  - `MASTER_kinetic_annotated.csv` (0.06 MB)
  - `MASTER_static_annotated.csv` (0.03 MB)
  - `MASTER_timeseries_annotated.csv` (2.32 MB)
  - `calibration_metadata.csv`
  - `data_dictionary.csv`
  - `README.md`
- **Licence:** **CC BY 4.0** (Zenodo, V).
- **Schema (V, data dictionary):**
  - run and conditions:
    - `experiment` (EXP-01..12; one shaken plate plus a paired static plate, same inoculum and day);
    - `species` (7 strains);
    - `condition` (Pulsed or Continuous shaking);
    - `plate_type`;
    - `medium` (one run used RCM in error and is excluded);
  - plate position: `well`, `replicate` (plate rows B–G), `row`, `col`;
  - readouts: **`t0`** (OD at 0 h), `endpoint` (24 h), `max_OD`, `time_max_h`, `AUC_raw`, `AUC_delta` (baseline-corrected);
  - QC: **`status` (Included/Excluded), `exclusion_category`, `exclusion_reason`**, `source_file`.
  - The time series is read every 0.5 h from 0 to 24 h.
- **Claim types → verifier:**
  - net loss and ratio against t0;
  - shaken vs static within an experiment (paired-plate CTRL_RATIO);
  - REPLICATE across rows;
  - CONSISTENCY across runs;
  - a QC confounder (excluded wells must not be counted);
  - KINETIC.
- **Variety added:**
  - anaerobic gut bacteria;
  - a physical "treatment" (agitation);
  - a real exclusion log.
- **Effort:** low, about 1–2 h.
- **Evidence:** Alexandria `a_zen_growth`; `s_zen_23215813`, `s_zen23215813_readme`, `s_zen23215813_dict`.

## 9. JUMP Cell Painting cpg0016 (subset by source and plate)

- **Landing:**
  - https://broadinstitute.github.io/jump_hub/explanations/data_description.html
  - metadata: https://github.com/jump-cellpainting/datasets
  - registry: https://registry.opendata.aws/cellpainting-gallery/
- **Download:**
  - Metadata tables (plate, well, compound, perturbation_control and microscope config, as `.csv` or `.csv.gz`) are under `metadata/` in the datasets repository. File names follow the schema doc; U.
  - Per-plate well-level profiles live at `s3://cellpainting-gallery/cpg0016-jump/source_<n>/workspace/profiles/<batch>/<plate>/…parquet` (pattern from `jump-cellpainting/datasets` issue #169; U).
  - The assembled, batch-corrected compound profiles are at https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump-assembled/source_all/workspace/profiles_assembled/COMPOUND/v1.0/profiles_var_mad_int_featselect_harmony.parquet (size U; batch-corrected, so less suited to raw-ish claims).
- **Licence:** **CC0 1.0** (registry, V). The metadata repository code is BSD-3-Clause.
- **Schema (V, metadata README):**
  - `WELL{Metadata_Plate, Metadata_Well, Metadata_JCP2022, Metadata_Source}`
  - `PLATE{Metadata_Plate, Metadata_Source, Metadata_Batch, Metadata_PlateType}`
  - `PERTURBATION_CONTROL{Metadata_JCP2022, Metadata_pert_type negcon|poscon|empty, Metadata_Name}` (e.g. DMSO → JCP2022_033924)
  - `COMPOUND{InChIKey, SMILES}`
  - microscope configuration per source.
  - The hub page says each sample plate carries 8 positive-control compounds, with DMSO negatives.
- **Claim types → verifier:**
  - CONSISTENCY across sources (labs) for the same control or compound;
  - FM4 against the DMSO spread;
  - positive-control QC_GATE;
  - FM2 position control from plate maps (TARGET2 plates recur in every source).
- **Variety added:** 12 data-generating sources (V, JUMP hub page) with different microscopes, and several plate types.
- **Effort:** moderate–high, about 5–8 h (S3 listing, choosing plates, a feature subset).
- **Evidence:** `w_jump`, `w_jump_wells`, `w_cpg_profiles` (no useful hits); `s_jump_desc`, `s_jump_datasets`, `s_jump_profile_index`, `s_jump_metadata_readme`, `s_cpg_registry`, `s_cpg_readme`.

## 10. LINCS Cell Painting (cpg0004; Way et al. 2022)

- **Landing:**
  - https://github.com/broadinstitute/lincs-cell-painting
  - profiles README: https://github.com/broadinstitute/lincs-cell-painting/blob/master/profiles/README.md
  - Zenodo release: https://zenodo.org/records/5008187 (repository zip, 110.9 MB; Zenodo licence field "other-open")
- **Download:** Level 3 (well-aggregated, with metadata) and Level 4a (normalised) per-plate `.csv.gz` files, tracked with DVC in the repository and mirrored in `cpg0004-lincs`. Exact paths and sizes U.
- **Licence:** the repository is dual-licensed: code BSD-3-Clause; **data, results and figures CC0 1.0** (repository page, V).
- **Schema (V):**
  - A549 cells, 1,571 compounds × **6 doses** × **5 technical replicates**;
  - 136 (LINCS Pilot 1) + 135 (LKCP) 384-well plates, in two batches;
  - per-plate `mad_robustize` normalisation, both whole-plate and DMSO-only;
  - consensus profiles.
- **Claim types → verifier:**
  - TREND over dose (new for our Cell Painting family);
  - REPLICATE across 5 replicates;
  - FM4 against DMSO;
  - CONSISTENCY across the two batches.
- **Variety added:** a dose dimension, a new cell line (A549) and an earlier lab era.
- **Effort:** moderate, about 3–5 h.
- **Evidence:** `w_lincs_cp`; `s_lincs_cp_readme`, `s_zen_5008187`, `s_lincs_cp_gh`, `s_cpg_readme`.

## 11. gCSI GR-based drug response (Genentech; Hafner et al. 2017, v1.3)

- **Landing:** http://research-pub.gene.com/gCSI_GRvalues2019/
- **Download:** http://research-pub.gene.com/gCSI_GRvalues2019/gCSI_GRdata_v1.3.tsv.tar.gz (or `.rds.tar.gz`). Size U.
- **Licence:** **CC BY 4.0**, as stated by ORCESTRA's gCSI record (Zenodo 4742696, read through Alexandria): "The data are provided under Creative Commons BY 4.0 license … Genentech provided the original data files on an 'as is' basis". The Genentech page itself states no licence.
- **Schema (V):**
  - Values table:
    - drug: `DrugName`, `Norm_DrugName`;
    - cell line: `CellLineName`, `Norm_CellLineName`, `PrimaryTissue`, `doublingtime`;
    - condition: `log10Concentration`, `TrtDuration`;
    - readouts: `relative_cell_count` (vs DMSO), `GR`, `activities.mean`, `activities.std` (across technical replicates);
    - experiments, when biological replicates exist.
  - Metrics table: GR50, GRmax, GR_AOC, and others.
- **Claim types → verifier:**
  - LEVEL and CTRL_RATIO on `relative_cell_count`;
  - REPLICATE across experiments;
  - TREND;
  - cross-lab disagreement with GDSC or CTRP for shared line–drug pairs.
- **Variety added:** an industrial lab, and cross-lab conflicts.
- **Weakness:** normalised only. There are no raw control wells or plates, and GR uses the nominal doubling time, not a measured time zero.
- **Effort:** low, about 1–3 h.
- **Evidence:** `w_gcsi`, `w_gcsi_files` (no hits); `s_gcsi`; Alexandria `a_zen_gcsi`, `a_zenrec_gcsi`.

## 12. Small-lab bundle (Zenodo records found through Alexandria; each < 0.5 MB)

These are small, real, messy lab tables: six labs and five assay types. Each needs a hand-written loader. The xlsx layouts are U.

| Record | Assay | File(s) | Licence | Controls / baseline | Claim types |
|---|---|---|---|---|---|
| [23968291](https://zenodo.org/records/23968291): lenvatinib resistance CRISPR screen in HCC (in vivo) | sgRNA counts | `CRISPR下机数据(2).xlsx` (0.26 MB) | CC BY 4.0 | **Plasmid library, pre-injection cells, vehicle tumours**, lenvatinib tumours; QC sheet | FOLD_VS_BASELINE; vehicle vs treated |
| [22971112](https://zenodo.org/records/22971112): erythroblast enucleation CRISPR screen | Raw sgRNA counts, 3 biological replicates | `Screen sequencing raw counts all replicates.xlsx` (0.4 MB) | CC BY 4.0 | Replicates (baseline sample U) | REPLICATE; fold change |
| [15311905](https://zenodo.org/records/15311905): ciprofloxacin × tetracycline in E. coli (Edinburgh) | Checkerboard OD600 growth, blank-corrected | `Fig-S1-Growth_rates-Checkerboard_assay.zip` (0.28 MB) + README | **CC0 1.0** | Blank correction; single-drug edges of the checkerboard; 3 media | COMBO (antagonism); TREND |
| [20682168](https://zenodo.org/records/20682168): HOXA10/11/13 qPCR | Per-well Cq (CFX export: Well, Fluor, Target, Content, Sample, Cq) | `Raw_qPCR_quantification_summaries.xlsx` (0.02 MB) | CC BY 4.0 | ACTB reference gene; Content column (NTC presence U) | ΔCq / ΔΔCq vs reference; replicate Cq spread |
| [21890050](https://zenodo.org/records/21890050): cytotoxicity of isolated compounds + checkerboards | WST absorbance, 3 replicates; MIC checkerboards | several xlsx (≈ 0.3 MB total) | CC BY 4.0 | **BLANK and 0.1% DMSO** wells | Blank-subtracted CTRL_RATIO; COMBO |
| [3957320](https://zenodo.org/records/3957320): caspase-3 kinetics (interferENZY format) | Enzyme progress curves at varied substrate | `interferENZY_caspase3.txt` (0.01 MB) + `LICENSE.txt` | CC BY 4.0 | Fixed enzyme, substrate series | Initial-rate comparisons; TREND |

**Evidence:**
- Alexandria `a_zen_crispr`, `a_zen_growth`, `a_zen_qpcr`, `a_zen_viability`, `a_zen_enzymeml`, `a_zen_elisa`;
- Zenodo API scrapes `s_zen_23968291`, `s_zen_22971112`, `s_zen_15311905`, `s_zen15311905_readme`, `s_zen_20682168`, `s_zen_21890050`, `s_zen_3957320`.

---

## Reserve (verified, not shortlisted)

- **GDSC1 raw** (63.34 MB, same licence as GDSC2). This is the legacy screen; use it if GDSC2 is taken.
- **PRISM 20Q2 primary screen** (single dose; MFI 77.28 MB; replicate treatment info 5.72 MB; CC BY 4.0).
- **Biolog Phenotype MicroArray PM-M1..M8**, breast cancer lines vs control lines ([Zenodo 17475784](https://zenodo.org/records/17475784); CC BY 4.0; about 15 xlsx files of 0.13–0.19 MB). Raw and processed absorbance on fixed metabolic plates.
- **Friman et al. flow cytometry** ([Zenodo 23695040](https://zenodo.org/records/23695040); CC BY 4.0). FlowJo statistics tables and sample annotations sit inside per-series zips of 6–93 MB, mixed with raw FCS. A README describes the layout.
- **cpg0002-jump-scope**: 90 JUMP-MOA compounds imaged on different microscopes. It uses the same plate map as our CPJUMP1 source, so it adds microscope variety but little else.
- **BeatAML 2.0 raw inhibitor values** (https://biodev.github.io/BeatAML2/; `beataml_wv1to4_raw_inhibitor_v4_dbgap.txt` on GitHub; data licensed **CC BY 4.0** per the page FAQ). Patient-derived ex vivo dose-response; columns and control fields U.

## Not suitable (with reasons)

| Source | Why not (now) | Evidence |
|---|---|---|
| RxRx3-core (Recursion, HF) | Readouts are learned embeddings, not interpretable measurements. The licence is a custom Recursion "Commercial End User License Agreement" with field-of-use carve-outs (neuroscience), not an open licence. Images are 17.4 GB. | `w_rxrx3core`, `s_rxrx3_license`, Alexandria `a_hf_rxrx`, `a_hfcard_rxrx3core` |
| CTRPv2 per-well data (Broad, CTD²) | The official per-well directory (`ctd2-data.nci.nih.gov/.../CTRPv2.0_2015_ctd2_ExpandedDataset/`) now redirects to NCI's Index of NCI Studies, and a DepMap forum thread reports the link broken. Only ORCESTRA's R `.rds` PSet was found (43 MB; Zenodo CC0; its policy text says DepMap CC BY 4.0). | `w_ctrp`, `s_ctrp_ctd2`, Alexandria `a_zenrec_ctrp` |
| ORCESTRA PharmacoSets (GDSC2, gCSI, CTRP …) | R S4 objects (`.rds`, 0.04–3.4 GB) that re-process the originals; use the original tables instead. Licence fields (CC0) conflict with the embedded source policies. | Alexandria `a_zenrec_gdsc2`, `a_zen_gcsi` |
| DrugComb raw data (Zenodo 18449193) | A single 2.0 GB CSV of % inhibition aggregated from ~30 source studies, with no plate, control or replicate fields. The underlying source licences vary, although the record says CC BY 4.0. | `w_combo_raw`, `s_zen_18449193` |
| BioGRID ORCS | Gene-level hit scores per screen only, with no replicate or control rows (MIT licence; human 717.79 MB). | `w_orcs`, `s_orcs_dl` |
| TSG101 genome-wide siRNA luciferase screen (Zenodo 6805594) | About 200 raw plate-reader `.asc` files with no well-to-siRNA or control annotation in the record. The layout would have to come from the paper. | `a_zen_luc`, `s_zen_6805594` |
| Broad Bioimage Benchmark Collection (BBBC013 etc.) | Images with dose and control ground truth but no per-well quantitative table; would need image analysis. | `w_bbbc_r` |
| Raw-FASTQ CRISPR screens (Mac2a, MOLT-4 Brunello; 10–45 GB) and Mellor PRIMPOL (31.9 GB record) | Sequencing reads, or count tables buried in very large records. | `a_zen_crispr`, `a_zen_viability`, `w_crispr_counts` |
| High-content RTgill-W1 (Zenodo 17951793, 121 GB) | Images. | `a_zen_hcs` |
| Raw flow cytometry (yeast spillover FCS sets, Ki-67/Bcl-2 7.9 GB) | FCS event files, so gating is needed; no summary tables. | `a_zen_flow` |
| ELISA | No per-well plate dataset with standards and blanks found, only figure-level summaries. | `w_elisa_r`, `a_zen_elisa` |
| AstraZeneca pan-cancer combination screen (AACR figshare collection 7209247) | Supplementary tables S1–S13, probably summary-level. The licence badge reads only "CC" and could not be resolved. Deferred. | `w_combo_raw`, `s_az_combo` |
| NCATS Matrix combination screening | Only project pages were found; no bulk download. | `w_ncats_matrix_r` |
| EUbOPEN Cell Painting (HF `Zenodo-ML/EUbOPEN-Cell-Painting-Dataset`) | A mirror with licence "other"; the original was not checked. | Alexandria `a_hf_cellpaint` |
| L1000 (LINCS gene expression) | Multi-GB levels 3–4; out of scope for the size budget, not scouted further. | `w_lincs_cp` (clue.io hit) |

---

## Firecrawl Alexandria: what it is and what it returned

**What it is** (V; `docs.firecrawl.dev/features/alexandria`, `alexandria.firecrawl.dev`, the v2 OpenAPI spec):
- Alexandria is "a library of data providers your agents can call". It is a catalogue of third-party API tools behind the same Firecrawl key.
- **Discovery is free:**
  - `POST /v2/search` with `sources: ["alexandria"]`;
  - Find Tools: `POST /v2/scrape` with `alexandria: {provider: "firecrawl", capability: "find-tools", options}`.
- **Execution** is `POST /v2/scrape` with `alexandria: {provider, capability, options}`, charged at each tool's listed price. Results come back in `data.alexandria[]` with `creditsCost`.
- The Find Tools catalogue listed **914 provider groups**.
- **Data-relevant providers:**
  - `zenodo-org`: `search_records`, `record`, `record_versions`; 5 credits each.
  - `huggingface-co`: `hub/datasets`, `hub/dataset`, `hub/card`; 5 each.
  - `geo-ncbi-nlm-nih-gov`: `datasets/search`, `series`, `sample`, `platform`; 5 each.
  - `pubchem-ncbi-nlm-nih-gov` and `ebi-ac-uk` (ChEMBL); 5 each.
  - Harvard Dataverse (elections only).
  - `firecrawl-datasets`: Firecrawl's own licensed slices (eCFR, SEC filers, openFDA labels and recalls, patents, ClinicalTrials.gov; 1 credit per record, listing free). **It contains no assay tables.**
- **"Evals"** on Alexandria are provider benchmark pages, e.g. "Datasets & reference" and "Research papers" under `alexandria.firecrawl.dev/benchmarks/...`. **"RL grounding"** is not a named product in the docs read; it is the organizers' wording.
- Access worked with the competition key: no `THIRD_PARTY_DATA_TERMS_REQUIRED` errors for the Zenodo, HF or GEO providers. This settles the "Alexandria access unverified" note in `PARTNER_OPTIONS.md`.

**What it returned for this search:** 22 paid calls (110 credits) and 13 free discovery calls.
- **Zenodo `search_records` (×13).** This was the most useful source of new small-lab tables. It surfaced the gut-bacteria kinetics set (#8) and all six small-lab records (#12), plus the Biolog PM set and the Friman flow tables (reserve). Results carry licence, total size and description, so screening needed no extra scrape.
- **Zenodo `record` (×4).** Exact file names, sizes, checksums and licences:
  - for EU-OPENSCREEN (#4);
  - and the data-usage statements inside ORCESTRA's GDSC2, CTRPv2 and gCSI PSets. The gCSI statement is the only CC BY 4.0 evidence we have for #11.
- **Hugging Face `hub/datasets` (×3) and `hub/card` (×1):**
  - RxRx3-core: metadata schema plus licence, which led to the not-suitable verdict;
  - a CC BY 4.0 PRISM mirror;
  - an EUbOPEN Cell Painting mirror.
- **GEO `datasets/search` (×1).** CRISPR-screen GSE accessions (e.g. GSE296642, GSE302052). Not used: GEO supplementary count tables vary in format and would need per-series inspection.

**Verdict for the writeup:** Alexandria's Zenodo provider was the efficient front door for long-tail lab deposits. Web search found the big consortium sources (ALMANAC, GDSC, PRISM, DepMap, JUMP, Tox21). Alexandria adds no assay data of its own: it proxies public repository APIs.

## Spend

- **Firecrawl: 250 credits**, measured from the team balance before and after each of 9 runs (11,025 → 10,775). By call type, as reported by the API:
  - search: 80 credits (46 OK; 12 rate-limited at 0 credits, then retried);
  - URL scrape: 60;
  - Alexandria: 110.
- **Modal:** app `assay-lab-fc-scout`, 9 ephemeral runs, all **stopped** (checked with `modal app list`).
  - 617 s of function wall time in total, at 0.25 CPU and 0.5 GiB.
  - Estimate, using assumed Modal list rates (not checked this session): 617 s × (0.25 core × $0.0000131/core-s + 0.5 GiB × $0.00000222/GiB-s) ≈ **$0.003**. Allowing for container start-up and minimum billing, it is **under $0.02**.
  - Modal's CLI shows no per-app cost, so this is an estimate, not a billed figure.
- Nothing was downloaded, uploaded or pushed. Only `assay_lab/sources/` was written.

## Suggested download order for the coordinator (main session)

Record the URL, sha256 and licence text for each file into a per-source `PROVENANCE.md`.

1. ALMANAC zip (82 MB) and `ALMANAC_DataFields.txt`.
2. Gut-bacteria CSVs (2.4 MB).
3. PRISM secondary: MFI, replicate treatment info, pooling and cell-line info (≈ 210 MB).
4. GDSC2 raw appeared on the preliminary list. Excluded from the release.
5. Bioindicators community file (33 MB).
6. The six small-lab records (≈ 1.3 MB).
7. Tox21 ER trio (35 MB), to confirm the schema.
8. DepMap raw counts and maps (≈ 520 MB).
9. EU-OPENSCREEN (1.35 GB).
10. JUMP and LINCS Cell Painting subsets, after listing S3 paths.
