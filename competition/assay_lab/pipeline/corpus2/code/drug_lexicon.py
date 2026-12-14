"""corpus2: drug / compound detector for unit selection (no download; hand-written). Each hit is tagged with HOW it matched:
  named_almanac  a synonym from casestudy/code/aliases.DRUGS (the 102 ALMANAC drugs; also gives the NSC)
  named_list     the hand-written list below (approved anticancer drugs, common research inhibitors, natural products)
  named_stem     an INN-style stem (-tinib, -platin, -rubicin, -taxel, -ciclib, -parib, -lisib, ...)
  code           a compound code (letters + >= 3 digits, e.g. AZD6244, LY294002, MK-2206, BAY 11-7082), not a cell-line key
  compound_id    a numbered compound ('compound 5a', 'complex 3', 'derivatives 7b', '#5333') or a table row label under a
                 'Compound'/'Drug'/'Complex' header
  abbrev_defined an abbreviation the paper itself defines for a drug or a chemical-looking name ('temozolomide (TMZ)')
Precision matters less than recall here: the extractor (and later rules) decide whether a unit holds a drug-response claim."""
import re
import sys

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/casestudy/code")
from aliases import DRUGS  # noqa: E402

NAMED = """
abemaciclib acalabrutinib adagrasib afatinib alectinib alisertib alpelisib altretamine amsacrine anastrozole apalutamide
arsenic trioxide asciminib atezolizumab avapritinib axitinib azacitidine belinostat bendamustine bevacizumab bexarotene bicalutamide
binimetinib bleomycin bortezomib bosutinib brentuximab brigatinib busulfan cabazitaxel cabozantinib calaspargase capecitabine
capivasertib capmatinib carboplatin carfilzomib carmustine ceritinib cetuximab chlorambucil cisplatin cladribine clofarabine
cobimetinib copanlisib crizotinib cyclophosphamide cytarabine dabrafenib dacarbazine dacomitinib dactinomycin daratumumab
darolutamide dasatinib daunorubicin decitabine degarelix docetaxel doxorubicin durvalumab duvelisib elacestrant enasidenib
encorafenib entrectinib enzalutamide epirubicin erdafitinib eribulin erlotinib estramustine etoposide everolimus exemestane
fedratinib floxuridine fludarabine fluorouracil flutamide fulvestrant futibatinib gefitinib gemcitabine gilteritinib glasdegib
goserelin hydroxyurea ibrutinib idarubicin idelalisib ifosfamide imatinib infigratinib inotuzumab irinotecan ivosidenib
ixabepilone ixazomib lapatinib larotrectinib lenalidomide lenvatinib letrozole leucovorin lomustine lorlatinib lurbinectedin
melphalan mercaptopurine methotrexate midostaurin mitomycin mitotane mitoxantrone mobocertinib momelotinib neratinib nilotinib
niraparib nivolumab olaparib omacetaxine osimertinib oxaliplatin pacritinib paclitaxel palbociclib panobinostat pazopanib
pembrolizumab pemetrexed pemigatinib pexidartinib pomalidomide ponatinib pralatrexate pralsetinib procarbazine raloxifene
regorafenib ribociclib ripretinib romidepsin rucaparib ruxolitinib selinexor selpercatinib selumetinib sonidegib sorafenib
sotorasib streptozocin sunitinib talazoparib tamoxifen tazemetostat tegafur temozolomide temsirolimus teniposide thalidomide
thioguanine thiotepa tipiracil tivozanib topotecan toremifene trabectedin trametinib trastuzumab tretinoin trifluridine
tucatinib vandetanib vemurafenib venetoclax vinblastine vincristine vindesine vinflunine vinorelbine vismodegib vorinostat
zanubrutinib zoledronic acid zoledronate
nedaplatin lobaplatin satraplatin picoplatin pirarubicin amrubicin aclarubicin valrubicin nimustine fotemustine ranimustine
camptothecin hydroxycamptothecin 10-hydroxycamptothecin SN-38 belotecan exatecan gimatecan rubitecan
5-fluorouracil 5-FU 5-azacytidine gemcitabine nab-paclitaxel abraxane taxol adriamycin
actinomycin D mitomycin C doxorubicin hydrochloride ara-C cytosine arabinoside 6-mercaptopurine 6-thioguanine
all-trans retinoic acid ATRA arsenic dexamethasone prednisolone prednisone hydrocortisone
metformin phenformin chloroquine hydroxychloroquine bafilomycin wortmannin rapamycin sirolimus staurosporine
tunicamycin thapsigargin brefeldin cycloheximide nocodazole colchicine
combretastatin podophyllotoxin vinca epothilone ixabepilone patupilone discodermolide
cyclopamine itraconazole ketoconazole niclosamide ivermectin mebendazole albendazole fenbendazole disulfiram auranofin
salinomycin monensin nigericin digoxin digitoxin ouabain oleandrin bufalin cinobufagin
ganetespib geldanamycin tanespimycin alvespimycin luminespib onalespib 17-AAG 17-DMAG
nutlin nutlin-3 nutlin-3a idasanutlin RG7388 MI-773 navitoclax obatoclax sabutoclax gossypol AT-101 TW-37 HA14-1
tariquidar zosuquidar verapamil cyclosporine cyclosporin valspodar elacridar
entinostat mocetinostat givinostat resminostat abexinostat pracinostat quisinostat trichostatin valproic acid valproate
sodium butyrate butyrate tubastatin ricolinostat citarinostat
decitabine zebularine guadecitabine RG108 GSK126 EPZ-6438 UNC1999 tazemetostat JQ1 I-BET151 I-BET762 OTX015 birabresib
molibresib dBET6 ARV-771 ARV-825 MZ1 PROTAC
alisertib barasertib tozasertib danusertib volasertib rigosertib BI2536 onvansertib
roscovitine seliciclib flavopiridol alvocidib dinaciclib SNS-032 AT7519 milciclib trilaciclib
buparlisib pictilisib taselisib apitolisib dactolisib gedatolisib omipalisib voxtalisib pilaralisib serabelisib
ipatasertib afuresertib uprosertib perifosine miltefosine triciribine MK-2206 GSK690693
ridaforolimus sapanisertib vistusertib torin1 torin2 torin-1 torin-2 PP242 INK128 AZD8055 AZD2014 OSI-027
selumetinib refametinib pimasertib PD0325901 PD98059 U0126 SCH772984 ulixertinib ravoxertinib LY3214996
sorafenib regorafenib vemurafenib dabrafenib encorafenib PLX4720 PLX4032 LY3009120 belvarafenib
saracatinib bosutinib PP2 SU6656 KX2-391 tirbanibulin
tofacitinib baricitinib momelotinib AZD1480 WP1066 stattic S3I-201 napabucasin cryptotanshinone
foretinib tepotinib savolitinib SU11274 PHA-665752
linsitinib OSI-906 BMS-754807 NVP-AEW541 picropodophyllin
AG1478 AG490 tyrphostin canertinib pelitinib poziotinib rociletinib olmutinib nazartinib lazertinib icotinib
AEE788 BIBW2992 CI-1033 HKI-272 EKB-569 PD153035 ZD6474
sunitinib semaxanib SU5416 SU6668 vatalanib cediranib motesanib nintedanib brivanib dovitinib anlotinib apatinib fruquintinib
quizartinib crenolanib sorafenib lestaurtinib gilteritinib midostaurin
imatinib nilotinib dasatinib ponatinib bafetinib rebastinib GNF-2 GNF-5
ibrutinib acalabrutinib zanubrutinib spebrutinib tirabrutinib
olaparib veliparib niraparib rucaparib talazoparib pamiparib AZD2461
AZD7762 prexasertib LY2606368 MK-8776 SCH900776 CHIR-124 UCN-01 adavosertib MK-1775 AZD1775 AZD6738 ceralasertib
berzosertib VE-821 VE-822 VX-970 KU-55933 KU-60019 AZD0156 NU7441 NU7026 M3814 peposertib
bortezomib carfilzomib ixazomib oprozomib marizomib delanzomib MG132 MG-132 lactacystin epoxomicin
CB-5083 NMS-873 eeyarestatin
pevonedistat MLN4924 TAK-243 MLN7243
venetoclax ABT-199 ABT-263 ABT-737 A-1331852 A-1155463 S63845 AZD5991 AMG-176 MIK665 WEHI-539
birinapant LCL161 GDC-0152 AT-406 SM-164 xevinapant
erastin RSL3 ML162 ML210 FIN56 sulfasalazine sorafenib imidazole ketone erastin IKE
ferrostatin liproxstatin necrostatin Z-VAD-FMK emricasan
CB-839 telaglenastat BPTES 2-deoxyglucose 2-DG 3-bromopyruvate lonidamine dichloroacetate oxamate FX11 GSK2837808A
BAY-876 WZB117 STF-31 orlistat C75 TOFA cerulenin TVB-2640 fatostatin simvastatin lovastatin atorvastatin fluvastatin
rosuvastatin pitavastatin pravastatin mevastatin
methotrexate pemetrexed raltitrexed pralatrexate trimetrexate
celecoxib aspirin indomethacin ibuprofen sulindac diclofenac naproxen
tamoxifen 4-hydroxytamoxifen 4-OHT endoxifen raloxifene bazedoxifene fulvestrant
abiraterone enzalutamide bicalutamide flutamide nilutamide apalutamide darolutamide galeterone
letrozole anastrozole exemestane
curcumin resveratrol quercetin genistein EGCG epigallocatechin gallate apigenin luteolin kaempferol berberine
emodin baicalein baicalin wogonin silibinin silymarin honokiol magnolol celastrol triptolide parthenolide
withaferin andrographolide ursolic acid oleanolic acid betulinic acid glycyrrhetinic acid tanshinone shikonin
piperlongumine capsaicin sulforaphane indole-3-carbinol diindolylmethane DIM thymoquinone plumbagin juglone
artemisinin artesunate dihydroartemisinin artemether lycorine evodiamine matrine oxymatrine tetrandrine
cucurbitacin ginsenoside paeonol osthole icariin icaritin cardamonin xanthohumol isoliquiritigenin licochalcone
fisetin myricetin naringenin hesperetin chrysin galangin nobiletin tangeretin rutin
gambogic acid allicin diallyl disulfide garcinol mangiferin ellagic acid gallic acid caffeic acid CAPE
ferulic acid chlorogenic acid rosmarinic acid carnosic acid carnosol oridonin brusatol bruceantin
camptothecin homoharringtonine harringtonine emetine cephaeline anisomycin narciclasine pancratistatin
ellipticine noscapine colchicine
cannabidiol CBD THC tetrahydrocannabinol anandamide
melatonin vitamin D calcitriol menadione vitamin K3 ascorbate ascorbic acid vitamin C selenite sodium selenite
auranofin cisplatin carboplatin oxaliplatin transplatin
doxycycline minocycline tigecycline azithromycin clarithromycin
nelfinavir ritonavir lopinavir
propranolol carvedilol
statins
gemcitabine elaidate
TMZ DOX PTX GEM OXA VCR MTX CPT-11 ATO DDP ADR DTX HCPT L-OHP BTZ DAC CBD THC AEA EGCG MMC Act-D CBDCA PEM TPT RAPA PTL TPL
CTX NVB VRB CPT DHA ARS
"""

STEMS = (r"(?:[a-z]{2,}(?:tinib|anib|fenib|ciclib|parib|lisib|zomib|platin|rubicin|taxel|mycin|citabine|trexed|trexate|mustine|"
         r"tecan|poside|inostat|olimus|sertib|degib|metinib|rasib|tuzumab|ximab|zumab|mumab|lutamide|oxifene|dronate|nutlin|"
         r"brutinib|alisib|eclax|toclax|staurin|epothilone|mide|stat)|[a-z]{4,}ib)")
STEM_RX = re.compile(r"(?<![A-Za-z0-9\-])(" + STEMS + r")(?![A-Za-z0-9])", re.I)
STEM_STOP = {"streptomycin", "penicillin", "amphotericin", "gentamicin", "kanamycin", "neomycin", "ampicillin", "nystatin",
             "hygromycin", "geneticin", "blasticidin", "zeocin", "puromycin", "statistics", "stat", "thermostat", "rheostat", "amide", "imide", "peptide", "nucleotide", "polyamide", "acrylamide",
             "bisacrylamide", "formamide", "acetamide", "dimethylformamide", "dimethylacetamide", "sulfonamide", "carboxamide",
             "glucuronide", "bromide", "chloride", "fluoride", "iodide", "oxide", "peroxide", "hydroxide", "sulfide", "cyanide",
             "nitrosamide", "benzamide", "nicotinamide", "phalloidin", "peptidomimetic", "hstat", "cytostat", "kinetics"}

CODE_RX = re.compile(r"(?<![A-Za-z0-9\-/])((?:[A-Z]{2,6}[- ]\d{1,3}-\d{3,5}|[A-Z]{2,6}-[A-Z]{1,6}-?\d{2,6}[A-Za-z]?|"
                     r"[A-Z][A-Za-z]{0,7}-?\d{2,8}[A-Za-z]{0,3}(?:-\d{1,4}[A-Za-z]?)?))(?![A-Za-z0-9])")
CODE_STOP = re.compile(r"^(?:IC|GI|EC|LC|CC|ED|TD|LD|ID|IR|CI|LC|TGI)[- ]?\d|^CD[- ]?\d+|^PD[- ]?L?\d$|"
                       r"^(?:X-100|CO2|CA-?\d|KIAA|Igepal|PEG|Tween|Brij|MCDB|Triton|NP-40|V600|T790|L858|G12)|^(?:TP|CDK|HER|ERBB|BRCA|SOX|OCT|"
                       r"KLF|MMP|IL|TNF|TGF|VEGF|FGF|EGF|PDGF|IGF|HIF|STAT|JAK|ATP|ADP|NAD|COX|ALDH|ABC|SLC|LINC|MIR|ZNF|TMEM|CYP|"
                       r"UGT|GST|HLA|KRT|COL|ITG|CXCL|CCL|CXCR|CCR|TLR|NOX|GPX|SOD|PARP|CASP|BCL|MCL|BAX|BAK|PCNA|KI|RPMI|DMEM|"
                       r"MEM|PBS|FBS|DMSO|ISO|ATCC|CRL|HTB|CCL|ACC|JCRB|RCB|KCLB|ECACC|DSMZ|CVCL|NSC|PMC|PMID|DOI|ISSN|"
                       r"WST|CCK|XTT|MTS|MTT|SRB|GSE|GSM|SRR|PRJNA|SAMN|RRID|AB|SCR|NCT|ChiCTR|ISRCTN|BL|PL|SN|ED|EU|USA|CN|JP|"
                       r"UK|DE|FR|IT|ES|KR|TW|ROS|SD|SEM|SE|CI|OR|HR|RR|PH|PE|FITC|APC|DAPI|EDTA|EGTA|HEPES|TRIS|SDS|BSA|NP|"
                       r"Fig|Figure|Table|Supplementary|Section|Scheme|Eq|Ref|ref|No|Vol|pp|Ser|Thr|Tyr|Lys|Arg|Asp|Glu|"
                       r"Gly|Ala|Val|Leu|Ile|Pro|Phe|Trp|Met|Cys|Asn|Gln|His|NM|NR|XM|NC|NG|NP|XP|ENSG|ENST|rs)[- ]?\d", re.I)
CPD_RX = re.compile(r"(?<![A-Za-z])((?:compounds?|cpds?\.?|complex(?:es)?|derivatives?|analog(?:ue)?s?|ligands?|conjugates?|"
                    r"hybrids?|chalcones?|agents?|molecules?|inhibitors?)\s+\(?\**\s?(?:[0-9]{1,3}[a-z]{0,2}|[IVX]{1,4}[a-z]?)"
                    r"(?:\s?[-–]\s?[0-9]{1,3}[a-z]{0,2})?\**\)?)(?![A-Za-z0-9])", re.I)
CPD_HEADER = re.compile(r"^\s*(?:compounds?|comp\.?|cpds?\.?|entry|drugs?|complex(?:es)?|agents?|inhibitors?|treatments?|"
                        r"derivatives?|ligands?|samples?|no\.?|code|name|molecules?|analog(?:ue)?s?)\b", re.I)
ROW_ID = re.compile(r"^\s*\(?\**(?:[0-9]{1,3}[a-z]{0,2}|[A-Za-z]{1,8}[- ]?[0-9]{1,5}[a-z]{0,2})\**\)?\s*$")


HASH_ID = re.compile(r"(?<![A-Za-z0-9&])(#\d{3,6})(?![0-9])")
ABBR_DEF = re.compile(r"([A-Za-z0-9][A-Za-z0-9\-,'()\[\] ]{2,80}?)\s\(([A-Z][A-Za-z0-9\-]{1,9})\)")
CHEMISH = re.compile(r"(?:ine|ol|one|ide|ate|in|ene|ane|yl|acid|oid|ose|amide|azole|mycin|xanthone|quinone|coumarin|flavone|"
                     r"compound|complex|derivative|extract|fraction|conjugate|analog(?:ue)?|inhibitor|agonist|antagonist|drug|"
                     r"nanoparticles?|peptide|toxin|saponin|alkaloid|polysaccharide)$", re.I)
ABBR_STOP = {"DMSO", "PBS", "FBS", "MTT", "MTS", "SRB", "CCK", "WST", "ATP", "ROS", "DNA", "RNA", "EDTA", "SDS", "BSA", "PI", "DAPI",
             "FITC", "GFP", "HPLC", "NMR", "MS", "UV", "IR", "TEM", "SEM", "DLS", "MMP", "NAC", "GSH", "LDH", "NO", "OD", "SD", "CI",
             "DMEM", "RPMI", "MEM", "HBSS", "TBS", "PFA", "CV", "RT", "ER", "PR", "AR", "EGF", "TNF", "IL", "CM", "EV", "NC", "WT", "KO",
             "PVDF", "DCM", "H2O2", "PEG", "XTT", "PMSF", "DMF", "DCFH-DA", "BCA", "PS", "PE", "RB", "BRDU", "HE", "PC", "TKI", "CO2",
             "HBS", "TERT", "GFAP", "INCENP", "XIAP", "DCF", "H2DCFDA", "JC-1", "ECL", "HRP", "TUNEL", "CFSE", "EDU", "MDA", "SOD",
             "CAT", "GPX", "DPPH", "ABTS", "FRAP", "TPC", "TFC", "TCA", "SRB", "WST-1", "WST-8", "CCK-8", "LC-MS", "LCMS", "ESI",
             "BIO-RAD", "NHDF", "OCR", "ECAR", "HCL", "MGSO4", "R-PE", "DCE", "G3P", "LPC", "NACL", "KCL", "THF", "DMAP", "DIPEA", "TEA", "TFA", "EDC", "HOBT", "NHS", "MEOH", "ETOH", "ACN", "PTFE", "FCS", "NBCS", "EMEM", "IMDM"}
PROTEINISH = re.compile(r"protein|kinase|receptor|factor|antibod|gene|enzyme|cyclin|ligase|domain|transporter|channel|marker|"
                        r"antigen|cytokine|chemokine|hormone|phosphatase|polymerase|synthase|oxidase|reductase|dehydrogenase", re.I)


def paper_abbreviations(text, is_line_key=None):
    """Abbreviations a paper defines for a drug/compound: 'temozolomide (TMZ)' (the name ends in a detected drug) or a
    chemical-looking name ('... fraction (PTF)', '... extract (GE)'). -> {abbr: name}"""
    out = {}
    for m in ABBR_DEF.finditer(text):
        name, ab = m.group(1).strip(), m.group(2)
        if ab.upper() in ABBR_STOP or len(ab) < 2 or re.fullmatch(r"[IVX]+", ab):
            continue
        tail = name.split(",")[-1].strip()
        words = tail.split()
        last = words[-1] if words else ""
        if not words or PROTEINISH.search(" ".join(words[-4:])):
            continue
        d = find_drugs(" ".join(words[-4:]), is_line_key)
        d_end = bool(d) and " ".join(words[-4:]).lower().endswith(d[-1][0].lower())
        if is_line_key and is_line_key(ab) and not d_end:
            continue  # a cell-line name, unless the paper defines it right after a known drug ('salinomycin (Sal)')
        shape = sum(ch.isupper() for ch in ab) >= 2 or (len(ab) <= 4 and d_end)  # 'TMZ', 'CDDP'; 'Dox' only after a known drug
        if shape and (d_end or CHEMISH.search(last)):
            out.setdefault(ab, " ".join(words[-6:]))
    return out


def _named_patterns():
    names = {}
    for nsc, (canon, syns) in DRUGS.items():
        for s in [canon] + syns:
            names.setdefault(s, ("named_almanac", nsc))
    for ln in NAMED.strip().split("\n"):
        pass
    # multiword names in the list are joined by the line layout: treat each whitespace token as a name, plus known multiword names
    multi = ["arsenic trioxide", "zoledronic acid", "actinomycin D", "mitomycin C", "doxorubicin hydrochloride", "cytosine arabinoside",
             "all-trans retinoic acid", "valproic acid", "sodium butyrate", "epigallocatechin gallate", "ursolic acid", "oleanolic acid",
             "betulinic acid", "glycyrrhetinic acid", "gambogic acid", "diallyl disulfide", "ellagic acid", "gallic acid", "caffeic acid",
             "ferulic acid", "chlorogenic acid", "rosmarinic acid", "carnosic acid", "vitamin D", "vitamin K3", "ascorbic acid",
             "vitamin C", "sodium selenite", "imidazole ketone erastin", "gemcitabine elaidate"]
    for m in multi:
        names.setdefault(m, ("named_list", None))
    skip = {"acid", "trioxide", "D", "C", "hydrochloride", "arabinoside", "retinoic", "all-trans", "sodium", "gallate", "vitamin",
            "K3", "imidazole", "ketone", "elaidate", "statins", "PROTAC", "arsenic", "vinca", "selenite", "disulfide", "diallyl"}
    for tok in NAMED.split():
        if tok not in skip and len(tok) >= 3:
            names.setdefault(tok, ("named_list", None))
    ci, cs = {}, {}
    for n, tag in names.items():
        (cs if n.isupper() else ci)[n] = tag  # all-caps names/codes (SN-38, ATRA, MK-2206) are case-sensitive
    rx_ci = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(x) for x in sorted(ci, key=len, reverse=True)) + r")(?![A-Za-z0-9])",
                       re.I)
    rx_cs = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(x) for x in sorted(cs, key=len, reverse=True)) + r")(?![A-Za-z0-9])")
    low = {k.lower(): v for k, v in ci.items()}
    return rx_ci, rx_cs, low, cs


RX_CI, RX_CS, LOW, CSN = _named_patterns()


def find_drugs(text, is_line_key=None, extra=None):
    """-> list of (surface, how, nsc or None), de-duplicated by lower-case surface, in order of appearance.
    extra: compiled case-sensitive regex of the paper's own drug abbreviations (how = 'abbrev_defined')."""
    hits = []
    if extra is not None:
        for m in extra.finditer(text):
            hits.append((m.start(), m.group(1), "abbrev_defined", None))
    for m in HASH_ID.finditer(text):
        hits.append((m.start(), m.group(1), "compound_id", None))
    for m in RX_CI.finditer(text):
        tag = LOW.get(m.group(1).lower())
        if tag:
            hits.append((m.start(), m.group(1), tag[0], tag[1]))
    for m in RX_CS.finditer(text):
        tag = CSN.get(m.group(1))
        if tag:
            hits.append((m.start(), m.group(1), tag[0], tag[1]))
    for m in STEM_RX.finditer(text):
        w = m.group(1)
        if w.lower() in STEM_STOP or w.lower() in LOW:
            continue
        hits.append((m.start(), w, "named_stem", None))
    for m in CODE_RX.finditer(text):
        w = m.group(1).strip()
        digits = sum(ch.isdigit() for ch in w)
        if digits < 3 or CODE_STOP.search(w) or re.fullmatch(r"[A-Z]{1,3}\d{3,4}", w) and is_line_key and is_line_key(w):
            continue
        if is_line_key and (is_line_key(w) or is_line_key(re.split(r"[-/_ ]", w)[0])):
            continue  # a cell line or a derived line name ('K562-NIR')
        hits.append((m.start(), w, "code", None))
    for m in CPD_RX.finditer(text):
        hits.append((m.start(), m.group(1).strip(), "compound_id", None))
    prio = {"named_almanac": 0, "named_list": 1, "named_stem": 2, "code": 3, "abbrev_defined": 4, "compound_id": 5}
    hits.sort(key=lambda h: (h[0], -len(h[1]), prio[h[2]]))
    out, seen = [], set()
    for _, s, how, nsc in hits:
        k = s.lower()
        if k in seen or any(k in x for x in seen if how in ("named_stem", "code")):
            continue
        seen.add(k)
        out.append((s, how, nsc))
    return out


def row_label_compound(header_first_cell, row_label, is_line_key=None):
    """A table row label is a compound when the header's first cell says Compound/Drug/Complex/Entry/... and the label looks like
    an identifier ('5a', '12', 'MK-2206', 'CPT-11') or a name, and is not a cell line."""
    if not CPD_HEADER.search(header_first_cell or ""):
        return None
    lab = re.sub(r"^\[[^\]]*\]\s*", "", row_label or "").strip()
    if not lab or len(lab) > 60 or (is_line_key and is_line_key(lab)):
        return None
    if ROW_ID.match(lab) or re.match(r"^[A-Za-z][A-Za-z0-9\-\s(),'+]{2,59}$", lab):
        return lab
    return None
