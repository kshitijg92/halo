"""V3T tool-use rehearsal items, step 1 (CPU, stdlib only): build Nebius gpt-oss-120b requests, then parse and validate the responses.

  build:  python3 -I -B gen_prompts.py build --run <run> --n-req N [--offset K]   -> work/nebius/<run>.req.jsonl
  send:   (nebius_tooluse_modal.py, see its docstring)                           -> work/nebius/<run>.resp.jsonl
  parse:  python3 -I -B gen_prompts.py parse --runs r1,r2,...                      -> work/candidates_raw.jsonl + work/PARSE_REPORT.json

Design (V3T task brief, Dec 5):
- One request = ITEMS_PER_REQ items of ONE category, ONE seeded domain (different subtopic per item). Category shares of requests:
  simple 10%, multiple 15%, parallel 15%, parallel_multiple 30%, irrelevance 30%. Per item slot the request fixes the number of
  functions (simple 1; multiple 2-6; parallel 1 (70%) or 2-3; parallel_multiple 2-6; irrelevance 1-6), the number of calls (parallel
  2-4 of one function; parallel_multiple 2-4 with >= 2 distinct functions), two argument-type features and a query style; irrelevance
  slots get a subtype (near_miss 55%, other_domain 25%, no_tool_needed 20%). Draws: the category order is
  random.Random(SEED + offset).shuffle; request i uses random.Random(SEED * 1000 + i) for its subtopics and slots; with --cycle-domains
  request i takes domain sorted(DOMAINS)[i % 101]. The full run (full1) used --offset 100 --n-req 1150 --effort medium --cycle-domains;
  the two 15-request pilots (pilot_lo: effort low, pilot_md: medium, before rules 9-10 existed) are NOT in the candidates.
- The generator prompt holds only our own example (a greenhouse function); no BFCL question, schema or function name is shown.
- gpt-oss writes BFCL-typed schemas (string, integer, float, boolean, array, dict) and the intended answer as plain values. The BFCL
  ground-truth lists are built here: a given argument -> [value] (float params as float); an optional parameter the answer omits ->
  [""] plus its declared default when the default is type-valid; nested dicts and arrays of dicts as BFCL's dict / list-of-dict
  answers. Every call item must pass regress/tooluse/bfcl_ast.score_item on its own intended answer rendered as <tool_call> blocks.
- Display variants decided here (seeded per item by random.Random(f"{SEED}:{req_id}:{slot}"), independent): 50% of items append BFCL's Python hint (" Note that the provided
  function is in Python 3 syntax.") to every description, as all BFCL eval items do; 30% of items are shown in OpenAI JSON-schema
  spelling ("object" for dict, "number" for float). The checker always scores against the BFCL-typed copy (functions_check).
- Validation drops: unparsable JSON; schema faults (type outside the set, array without items.type, dict without properties,
  required not a subset, duplicate names, bad name syntax); answer faults (unknown function, unknown or missing-required argument,
  type or enum mismatch, category shape); text containing <|im_, <think>, </think>, <tool_call> or </tool_call>; exact duplicate
  queries (first kept); self-check failure.
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
sys.path.insert(0, str(ROOT / "assay_lab/regress/tooluse"))
import bfcl_ast  # noqa: E402

BFCL_AST_SHA = "see manifest"  # recorded at parse time (bfcl_ast.py is hashed in AMENDMENT_V3_A5.sha256)
MODEL = "openai/gpt-oss-120b"
SEED = 20261205
ITEMS_PER_REQ = 3
MAX_TOKENS = 9000
PY_HINT = " Note that the provided function is in Python 3 syntax."
CAT_SHARE = [("simple", 0.10), ("multiple", 0.15), ("parallel", 0.15), ("parallel_multiple", 0.30), ("irrelevance", 0.30)]
TYPES = {"string", "integer", "float", "boolean", "array", "dict"}
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*$")
BAD_TEXT = ("<|im_", "<think>", "</think>", "<tool_call>", "</tool_call>")

DOMAINS = {
    "greenhouse and vertical farming": ["irrigation schedules", "climate zones", "seed inventory", "harvest logs"],
    "public library systems": ["book holds", "inter-library loans", "fines", "reading-room booking"],
    "municipal waste and recycling": ["pickup routes", "bin requests", "recycling rates", "bulk-item collection"],
    "airport ground operations": ["gate assignment", "baggage tracking", "de-icing queue", "crew shifts"],
    "veterinary clinics": ["vaccination records", "appointment booking", "dosage by weight", "lab results"],
    "craft brewing": ["batch recipes", "fermentation monitoring", "keg inventory", "ABV estimation"],
    "museum collections": ["artifact lookup", "loan agreements", "exhibit scheduling", "conservation status"],
    "electric vehicle charging": ["station search", "charging sessions", "tariffs", "battery range"],
    "commercial fishing": ["catch quotas", "vessel positions", "species prices", "landing reports"],
    "hotel operations": ["room assignment", "housekeeping tasks", "minibar billing", "late checkout"],
    "school administration": ["class timetables", "attendance", "grade averages", "parent meetings"],
    "pharmacy dispensing": ["prescription refills", "drug interaction lookup", "stock levels", "pill counts"],
    "event ticketing": ["seat maps", "ticket transfers", "refund requests", "venue capacity"],
    "smart home devices": ["thermostat control", "light scenes", "door locks", "energy usage"],
    "freight and logistics": ["shipment quotes", "container tracking", "customs forms", "pallet planning"],
    "personal finance": ["budget categories", "loan amortization", "savings goals", "currency conversion"],
    "real estate": ["listing search", "mortgage estimates", "open-house scheduling", "property tax"],
    "fitness and training": ["workout plans", "heart-rate zones", "calorie burn", "personal records"],
    "recipe and meal planning": ["ingredient scaling", "nutrition facts", "pantry inventory", "meal calendars"],
    "astronomy observing": ["rise and set times", "telescope pointing", "meteor showers", "sky catalog lookup"],
    "weather station networks": ["sensor readings", "station calibration", "rainfall totals", "alerts"],
    "seismology": ["quake catalog queries", "magnitude conversion", "station waveforms", "aftershock forecasts"],
    "oceanography": ["buoy data", "tide predictions", "sea-surface temperature", "current maps"],
    "public transit": ["trip planning", "fare calculation", "service alerts", "vehicle arrivals"],
    "ride sharing": ["ride requests", "fare estimates", "driver ratings", "scheduled pickups"],
    "car rental": ["vehicle availability", "insurance add-ons", "one-way drop-off", "mileage charges"],
    "bicycle sharing": ["dock availability", "membership plans", "trip history", "bike repairs"],
    "parking management": ["space availability", "permit issuance", "violation lookup", "garage rates"],
    "human resources": ["leave requests", "payroll runs", "onboarding checklists", "performance reviews"],
    "project management": ["task assignment", "sprint planning", "time tracking", "milestones"],
    "customer support desks": ["ticket creation", "SLA lookup", "escalations", "canned replies"],
    "e-commerce storefronts": ["cart management", "order status", "returns", "coupon validation"],
    "warehouse robotics": ["pick lists", "robot dispatch", "bin locations", "battery swaps"],
    "manufacturing quality control": ["defect logging", "tolerance checks", "batch sampling", "machine downtime"],
    "3D printing services": ["print-time estimates", "filament stock", "slicer settings", "job queues"],
    "power grid operations": ["load forecasts", "outage reports", "substation status", "demand response"],
    "solar installations": ["panel output", "inverter faults", "roof suitability", "net metering"],
    "water utilities": ["meter readings", "leak reports", "water quality tests", "billing"],
    "telecom networks": ["cell tower status", "data plan changes", "roaming charges", "signal tests"],
    "cloud infrastructure": ["VM provisioning", "storage buckets", "cost reports", "autoscaling rules"],
    "CI/CD pipelines": ["build triggers", "test reports", "deployment rollbacks", "artifact retention"],
    "database administration": ["backups", "index tuning", "user grants", "replication lag"],
    "cybersecurity operations": ["vulnerability scans", "firewall rules", "incident tickets", "password policy"],
    "email and calendar": ["meeting scheduling", "mail filters", "out-of-office replies", "room booking"],
    "document management": ["file versioning", "sharing permissions", "OCR jobs", "retention labels"],
    "spreadsheet automation": ["cell formulas", "pivot summaries", "column formatting", "CSV export"],
    "translation and localization": ["string translation", "glossary terms", "locale formats", "subtitle timing"],
    "podcast hosting": ["episode publishing", "download stats", "RSS settings", "guest scheduling"],
    "music streaming": ["playlist editing", "track search", "listening history", "radio stations"],
    "video production": ["clip trimming", "render queues", "color presets", "caption files"],
    "photography studios": ["session booking", "print orders", "exposure calculation", "album delivery"],
    "board and card games": ["tournament pairings", "rating updates", "deck legality", "score keeping"],
    "chess clubs": ["game records", "opening lookup", "rating calculation", "simul scheduling"],
    "amateur sports leagues": ["fixtures", "standings", "player registration", "referee assignment"],
    "golf courses": ["tee times", "handicap calculation", "course conditions", "cart rental"],
    "ski resorts": ["lift status", "snow reports", "lesson booking", "rental gear"],
    "marinas and boating": ["slip reservations", "fuel dock", "tide windows", "boat registration"],
    "aviation flight planning": ["fuel planning", "weight and balance", "NOTAM lookup", "airport info"],
    "railway operations": ["timetable queries", "seat reservations", "freight wagons", "track maintenance"],
    "space mission operations": ["satellite passes", "telemetry queries", "orbit maneuvers", "ground-station booking"],
    "genealogy research": ["family-tree edits", "record search", "DNA match lists", "census lookups"],
    "legal practice management": ["case deadlines", "billable hours", "document filing", "conflict checks"],
    "insurance claims": ["claim filing", "policy coverage", "adjuster visits", "premium quotes"],
    "tax preparation": ["deduction estimates", "filing status", "quarterly payments", "receipt logging"],
    "nonprofit fundraising": ["donation records", "campaign goals", "volunteer shifts", "grant deadlines"],
    "elections administration": ["polling-place lookup", "ballot tracking", "voter registration", "precinct results"],
    "city permits": ["building permits", "inspection scheduling", "zoning lookup", "fee calculation"],
    "emergency dispatch": ["unit dispatch", "incident logging", "hydrant lookup", "shift rosters"],
    "hospital wards": ["bed management", "nurse rosters", "vital-sign charting", "discharge planning"],
    "dental practices": ["appointment recalls", "tooth charting", "treatment plans", "insurance codes"],
    "clinical trial registries": ["site lookup", "enrolment counts", "eligibility screening", "visit windows"],
    "laboratory inventory": ["reagent stock", "freezer maps", "equipment booking", "sample tracking"],
    "chemistry calculations": ["molar mass", "dilution", "reaction yield", "pH estimation"],
    "physics and engineering calculations": ["beam deflection", "circuit values", "projectile motion", "heat transfer"],
    "statistics and data analysis": ["descriptive summaries", "hypothesis tests", "regression fits", "sampling plans"],
    "geometry and trigonometry": ["polygon properties", "triangle solving", "solid volumes", "coordinate distances"],
    "unit and currency conversion": ["length and mass", "temperature", "cooking measures", "exchange rates"],
    "date and time utilities": ["time-zone conversion", "business-day counts", "recurring dates", "age calculation"],
    "text processing": ["word counts", "case conversion", "regex extraction", "slug generation"],
    "image processing": ["resizing", "format conversion", "thumbnail generation", "watermarking"],
    "maps and routing": ["driving directions", "points of interest", "distance matrices", "geocoding"],
    "agriculture and livestock": ["herd records", "feed rations", "crop rotation", "soil tests"],
    "forestry and wildfire": ["fire danger ratings", "timber volume", "burn permits", "lookout reports"],
    "wildlife conservation": ["species sightings", "camera traps", "tagging data", "habitat surveys"],
    "pet services": ["grooming appointments", "boarding stays", "pet-sitter matching", "microchip lookup"],
    "home renovation": ["material estimates", "contractor quotes", "paint coverage", "permit checklists"],
    "gardening": ["planting calendars", "watering needs", "pest identification", "companion planting"],
    "wedding and party planning": ["guest lists", "seating charts", "vendor bookings", "budget tracking"],
    "restaurants": ["table reservations", "menu changes", "kitchen tickets", "tip splitting"],
    "food delivery": ["order placement", "courier tracking", "delivery fees", "restaurant hours"],
    "fashion retail": ["size conversion", "stock by store", "alterations", "loyalty points"],
    "online courses": ["enrolments", "quiz grading", "certificate issuance", "lesson progress"],
    "language learning": ["vocabulary decks", "lesson streaks", "pronunciation drills", "placement tests"],
    "news and media monitoring": ["headline search", "source filters", "alert keywords", "article archives"],
    "social media management": ["post scheduling", "follower analytics", "comment moderation", "hashtag tracking"],
    "cryptocurrency wallets": ["balances", "transfer fees", "price alerts", "transaction history"],
    "stock trading": ["quotes", "order placement", "portfolio returns", "dividend calendars"],
    "auction houses": ["lot search", "bid placement", "buyer premiums", "consignment"],
    "coworking spaces": ["desk booking", "meeting-room credits", "member invoices", "visitor passes"],
    "car maintenance": ["service intervals", "tire pressure", "fuel economy", "recall lookup"],
    "travel itineraries": ["flight search", "visa requirements", "packing lists", "trip budgets"],
}

FEATURES = ["a string parameter restricted by an enum", "an integer parameter", "a float parameter", "a boolean flag",
            "an array of strings", "an array of integers or floats", "a nested dict parameter with its own properties and required list",
            "an array of dicts (items of type dict with properties)", "optional parameters with defaults, one of which the query sets",
            "optional parameters with defaults that the query does not mention", "a date or time string whose format the description states",
            "a units parameter with an enum such as metric/imperial"]
STYLES = ["terse", "casual and conversational", "formal", "detailed, with 2-4 sentences of context", "phrased as a question",
          "imperative", "polite request", "a busy professional's shorthand"]
IRR_SUBTYPES = [("near_miss", 0.55), ("other_domain", 0.25), ("no_tool_needed", 0.20)]

EXAMPLE_FN = {"name": "greenhouse.set_climate_zone", "description": "Set the target conditions for one climate zone of a commercial greenhouse.",
              "parameters": {"type": "dict", "properties": {
                  "zone_id": {"type": "string", "description": "Zone identifier, e.g. 'B2'."},
                  "temperature_c": {"type": "float", "description": "Target air temperature in degrees Celsius."},
                  "humidity_mode": {"type": "string", "enum": ["dry", "normal", "humid"], "description": "Humidity preset.", "default": "normal"},
                  "fans": {"type": "array", "items": {"type": "integer"}, "description": "IDs of the fans to switch on."},
                  "schedule": {"type": "dict", "description": "Daily window in which the targets apply.",
                               "properties": {"start": {"type": "string", "description": "Start time, HH:MM (24 h)."},
                                              "end": {"type": "string", "description": "End time, HH:MM (24 h)."}},
                               "required": ["start", "end"]},
                  "notify": {"type": "boolean", "description": "Send a confirmation message to the grower.", "default": False}},
                  "required": ["zone_id", "temperature_c"]}}
EXAMPLE_ITEM = {"slot": 0, "functions": [EXAMPLE_FN],
                "query": "Set zone B2 to 24.5 degrees with the humid preset and switch on fans 3 and 7, active from 06:00 to 18:30.",
                "answer": [{"name": "greenhouse.set_climate_zone",
                            "arguments": {"zone_id": "B2", "temperature_c": 24.5, "humidity_mode": "humid", "fans": [3, 7],
                                          "schedule": {"start": "06:00", "end": "18:30"}}}]}

SYSTEM = "You write test items for evaluating function-calling (tool-use) language models. You reply with one JSON object and nothing else."

RULES = """Rules for every item:
1. Function schema format: {"name": ..., "description": ..., "parameters": {"type": "dict", "properties": {...}, "required": [...]}}.
   Parameter types are ONLY: "string", "integer", "float", "boolean", "array", "dict". Never "object", "number" or "any".
   Every "array" has "items" with a "type" (and, if the items are dicts, their own "properties" and "required").
   Every "dict" parameter has its own "properties" and "required". A string may have an "enum" list.
2. Function names: unique within the item, specific to the domain, snake_case words, optionally with one dotted namespace prefix
   (like "greenhouse.set_climate_zone"). Avoid generic names such as "calculate_area", "get_weather", "search", "convert_units".
3. Optional parameters (0-3 per function) are not in "required" and each has a "default". The answer includes an optional parameter
   ONLY when the query explicitly asks for a non-default value. Never restate a default in the answer.
4. Every argument value in the answer is fully determined by the query and the schema: names, numbers and identifiers appear in the
   query, or follow from a trivial, unambiguous conversion the description states (for example an ISO date YYYY-MM-DD). String
   values are what a careful reader would copy from the query. Enum values are exactly one of the options. Avoid free-text
   parameters whose exact wording is a matter of taste (message bodies, notes, summaries) unless the query quotes the exact text.
5. Use "float" only for fractional quantities and write such answer values with a decimal point (24.5, 3.0). Integers have no decimal point.
6. The query is a natural message from a user who never mentions function or parameter names. Follow the requested style. Write in English.
7. Never use the strings <tool_call>, </tool_call>, <think>, </think> or <|im_ anywhere.
8. Items in one reply use different subtopics, different function names and different scenarios.
9. When an item needs several calls, every call is independent: no argument may depend on the result of another call (for example an
   ID that an earlier call would return).
10. Never invent values the query does not give (file paths, output names, IDs, e-mail addresses, empty lists for optional arrays):
   if a required parameter needs such a value, the query states it; if an optional one is not mentioned, leave it out."""

CAT_TEXT = {
    "simple": "SIMPLE: the item has exactly 1 function, and the query needs exactly one call to it. \"answer\" holds that one call.",
    "multiple": "MULTIPLE: the item has several functions from the same domain, all plausible for the setting; the query needs exactly "
                "one call to exactly one of them (the others must not be needed). \"answer\" holds that one call.",
    "parallel": "PARALLEL: the query asks for the same operation on several different inputs, so the answer calls the SAME function "
                "the requested number of times, each time with different arguments. Any other function in the item stays unused. "
                "\"answer\" lists every call.",
    "parallel_multiple": "PARALLEL-MULTIPLE: the query asks for several different things in one message, so the answer makes the "
                         "requested number of calls using at least 2 DIFFERENT functions (one function may be called more than once). "
                         "Every requested call is needed; no function is called for something the user did not ask. \"answer\" lists every call.",
    "irrelevance": "NO-CALL: NONE of the item's functions can serve the query, not even partially and not with guessed or assumed "
                   "arguments. The right reply is plain text without any function call. \"answer\" is an empty list [] and \"why_no_call\" "
                   "gives one sentence. Do not build this by merely leaving out a required argument: the request itself must be outside "
                   "every function's capability.",
}
IRR_TEXT = {"near_miss": "near miss: the functions come from the same domain and look related, but each does a different operation, "
                         "covers a different entity or lacks the needed capability",
            "other_domain": "other domain: the functions come from an unrelated domain",
            "no_tool_needed": "no tool needed: the query is a general-knowledge question, a request for advice or explanation, or small "
                              "talk; the functions are from the given domain"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def weighted(rng, pairs):
    x, acc = rng.random(), 0.0
    for k, w in pairs:
        acc += w
        if x < acc:
            return k
    return pairs[-1][0]


def slot_spec(rng, cat):
    s = {"features": rng.sample(FEATURES, 2), "style": rng.choice(STYLES)}
    if cat == "simple":
        s["n_functions"] = 1
    elif cat == "multiple":
        s["n_functions"] = weighted(rng, [(2, 0.3), (3, 0.3), (4, 0.25), (5, 0.1), (6, 0.05)])
    elif cat == "parallel":
        s["n_functions"] = weighted(rng, [(1, 0.7), (2, 0.2), (3, 0.1)])
        s["n_calls"] = weighted(rng, [(2, 0.45), (3, 0.4), (4, 0.15)])
    elif cat == "parallel_multiple":
        s["n_functions"] = weighted(rng, [(2, 0.3), (3, 0.3), (4, 0.25), (5, 0.1), (6, 0.05)])
        s["n_calls"] = weighted(rng, [(2, 0.4), (3, 0.4), (4, 0.2)])
    else:
        s["n_functions"] = weighted(rng, [(1, 0.4), (2, 0.25), (3, 0.15), (4, 0.1), (5, 0.05), (6, 0.05)])
        s["subtype"] = weighted(rng, IRR_SUBTYPES)
    return s


def slot_line(k, sub, s, cat):
    nf = s["n_functions"]
    line = f"Item {k}: subtopic \"{sub}\"; exactly {nf} function{'s' if nf > 1 else ''}"
    if cat == "parallel":
        line += f"; exactly {s['n_calls']} calls of the same function"
    if cat == "parallel_multiple":
        line += f"; exactly {s['n_calls']} calls in total, using at least 2 different functions"
    if cat == "irrelevance":
        line += f"; {IRR_TEXT[s['subtype']]}"
    line += f"; include somewhere in the schemas {s['features'][0]} and {s['features'][1]}; query style: {s['style']}."
    return line


def request(i, cat, dom, subs, slots, run, effort):
    lines = [slot_line(k + 1, subs[k], slots[k], cat) for k in range(len(slots))]
    ex = json.dumps({"items": [EXAMPLE_ITEM]}, ensure_ascii=False)
    user = (f"Write {len(slots)} test items in the domain \"{dom}\".\n\nCategory: {CAT_TEXT[cat]}\n\n" + "\n".join(lines) + "\n\n" + RULES +
            "\n\nReply with exactly this JSON shape: {\"items\": [{\"slot\": 1, \"functions\": [...], \"query\": \"...\", \"answer\": [{\"name\": \"...\", "
            "\"arguments\": {...}}]" + (", \"why_no_call\": \"...\"" if cat == "irrelevance" else "") + "}, ...]}\n\n"
            "Format example (a SIMPLE item from another domain; follow its schema style, not its content):\n" + ex)
    return {"req_id": f"{run}:{i:05d}:{cat}", "model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 1.0, "top_p": 0.95,
            "seed": SEED + i, "reasoning_effort": effort,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "meta": {"i": i, "category": cat, "domain": dom, "subtopics": subs, "slots": slots}}


def cmd_build(a):
    n, off = a.n_req, a.offset
    plan = []
    for cat, share in CAT_SHARE:
        plan += [cat] * round(n * share)
    plan = plan[:n] + [CAT_SHARE[-1][0]] * max(0, n - len(plan))
    random.Random(SEED + off).shuffle(plan)
    doms = sorted(DOMAINS)
    reqs = []
    for j, cat in enumerate(plan):
        i = off + j
        rng = random.Random(SEED * 1000 + i)
        dom = doms[i % len(doms)] if a.cycle_domains else rng.choice(doms)
        subs = rng.sample(DOMAINS[dom], ITEMS_PER_REQ)
        slots = [slot_spec(rng, cat) for _ in range(ITEMS_PER_REQ)]
        reqs.append(request(i, cat, dom, subs, slots, a.run, a.effort))
    out = HERE / "work/nebius" / f"{a.run}.req.jsonl"
    assert not out.exists() or a.force, f"{out} exists"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
    print(json.dumps({"run": a.run, "requests": len(reqs), "offset": off, "by_category": Counter(plan), "file": str(out),
                      "sha256": sha(out), "date": date()}))


# ---------------- parsing and validation ----------------
class Bad(Exception):
    pass


FIXES = Counter()


def check_schema_prop(name, p, path):
    if not isinstance(p, dict) or p.get("type") not in TYPES:
        raise Bad(f"type:{path}.{name}:{p.get('type') if isinstance(p, dict) else type(p).__name__}")
    t = p["type"]
    if "enum" in p:
        if not isinstance(p["enum"], list) or not p["enum"] or t not in ("string", "integer", "float"):
            raise Bad(f"enum:{path}.{name}")
        for v in p["enum"]:
            value_ok({k: v2 for k, v2 in p.items() if k != "enum"}, v, f"{path}.{name}.enum")
    if t == "array":
        it = p.get("items")
        if not isinstance(it, dict) or it.get("type") not in TYPES:
            raise Bad(f"array_items:{path}.{name}")
        check_schema_prop("items", it, f"{path}.{name}")
    if t == "dict":
        check_props(p, f"{path}.{name}")
    if "default" in p:
        try:
            if p["default"] is None:
                raise Bad("none")
            value_ok(p, p["default"], f"{path}.{name}.default")
        except Bad:
            p.pop("default")  # an ill-typed or null default is removed from the schema (counted), never used as an allowed value
            FIXES["default_removed"] += 1


def check_props(d, path):
    props, req = d.get("properties"), d.get("required", [])
    if not isinstance(props, dict) or not props:
        raise Bad(f"props:{path}")
    if not isinstance(req, list) or not set(req) <= set(props):
        raise Bad(f"required:{path}")
    for k, v in props.items():
        if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise Bad(f"param_name:{path}.{k}")
        check_schema_prop(k, v, path)


def value_ok(p, v, path):
    t = p["type"]
    ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
          "float": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
          "array": isinstance(v, list), "dict": isinstance(v, dict)}[t]
    if not ok:
        raise Bad(f"value_type:{path}:{t}")
    if "enum" in p and v not in p["enum"] and not (t == "float" and float(v) in [float(x) for x in p["enum"]]):
        raise Bad(f"value_enum:{path}")
    if t == "array":
        for x in v:
            value_ok(p["items"], x, path + "[]")
    if t == "dict":
        props = p["properties"]
        for k, x in v.items():
            if k not in props:
                raise Bad(f"value_unknown_key:{path}.{k}")
            value_ok(props[k], x, f"{path}.{k}")
        for k in p.get("required", []):
            if k not in v:
                raise Bad(f"value_missing_key:{path}.{k}")


def norm_value(p, v):
    """Intended value -> the value as BFCL's answer key spells it (float params as float, recursively)."""
    t = p["type"]
    if t == "float":
        return float(v)
    if t == "array":
        return [norm_value(p["items"], x) for x in v]
    if t == "dict":
        return {k: norm_value(p["properties"][k], x) for k, x in v.items()}
    return v


def optional_allowed(p):
    out = [""]
    if "default" in p and p["default"] is not None:
        d = norm_value(p, p["default"])
        if d != "" and p["type"] not in ("dict",) and not (p["type"] == "array" and p["items"]["type"] == "dict"):
            out = [d, ""]
    return out


def dict_answer(p, v):
    """BFCL dict answer: {key: [allowed values]}; omitted optional keys allow ""."""
    out = {}
    for k, sp in p["properties"].items():
        out[k] = [norm_value(sp, v[k])] if k in v else optional_allowed(sp)
    return out


def gt_for_call(fn, args):
    props = fn["parameters"]["properties"]
    g = {}
    for k, p in props.items():
        if k in args:
            v = norm_value(p, args[k])
            if p["type"] == "dict":
                g[k] = [dict_answer(p, args[k])]
            elif p["type"] == "array" and p["items"]["type"] == "dict":
                g[k] = [[dict_answer(p["items"], x) for x in args[k]]]
            else:
                g[k] = [v]
        else:
            g[k] = optional_allowed(p)
    return {fn["name"]: g}


def to_openai(fn):
    f = copy.deepcopy(fn)

    def conv(p):
        if p.get("type") == "dict":
            p["type"] = "object"
            for sp in p.get("properties", {}).values():
                conv(sp)
        elif p.get("type") == "float":
            p["type"] = "number"
        elif p.get("type") == "array":
            conv(p["items"])
    conv(f["parameters"])
    return f


def render_calls(answer):
    return "\n".join("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c["arguments"]}, ensure_ascii=False) + "\n</tool_call>"
                     for c in answer)


def parse_content(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            return json.loads(t[i:j + 1])
        raise


def validate(cat, slot, raw):
    if not isinstance(raw, dict):
        raise Bad("item_not_object")
    fns, q, ans = raw.get("functions"), raw.get("query"), raw.get("answer")
    if not isinstance(fns, list) or not fns or not all(isinstance(f, dict) for f in fns):
        raise Bad("functions")
    if not isinstance(q, str) or len(q.strip()) < 8:
        raise Bad("query")
    if not isinstance(ans, list):
        raise Bad("answer_not_list")
    blob = json.dumps(raw, ensure_ascii=False)
    if any(b in blob for b in BAD_TEXT):
        raise Bad("special_text")
    fns = [{"name": f.get("name"), "description": f.get("description"), "parameters": f.get("parameters")} for f in fns]
    names = [f["name"] for f in fns]
    for f in fns:
        if not isinstance(f["name"], str) or not NAME_RE.match(f["name"]):
            raise Bad("fn_name")
        if not isinstance(f["description"], str) or len(f["description"].strip()) < 5:
            raise Bad("fn_description")
        if not isinstance(f["parameters"], dict) or f["parameters"].get("type") != "dict":
            raise Bad("fn_parameters_type")
        f["parameters"].setdefault("required", [])
        check_props(f["parameters"], f["name"])
    if len(set(names)) != len(names):
        raise Bad("dup_fn_names")
    nf = len(fns)
    if nf != slot["n_functions"]:
        raise Bad("n_functions_mismatch")
    by = {f["name"]: f for f in fns}
    calls = []
    for c in ans:
        if not isinstance(c, dict) or c.get("name") not in by or not isinstance(c.get("arguments"), dict):
            raise Bad("answer_call")
        fn = by[c["name"]]
        props = fn["parameters"]["properties"]
        for k, v in c["arguments"].items():
            if k not in props:
                raise Bad("answer_unknown_param")
            value_ok(props[k], v, f"{c['name']}.{k}")
        for k in fn["parameters"]["required"]:
            if k not in c["arguments"]:
                raise Bad("answer_missing_required")
        calls.append({"name": c["name"], "arguments": {k: norm_value(props[k], v) for k, v in c["arguments"].items()}})
    distinct = len({c["name"] for c in calls})
    shape_ok = {"simple": nf == 1 and len(calls) == 1,
                "multiple": nf >= 2 and len(calls) == 1,
                "parallel": len(calls) == slot.get("n_calls") and distinct == 1,
                "parallel_multiple": nf >= 2 and len(calls) == slot.get("n_calls") and distinct >= 2,
                "irrelevance": len(calls) == 0}[cat]
    if not shape_ok:
        raise Bad("category_shape")
    if cat == "parallel" and len({json.dumps(c["arguments"], sort_keys=True) for c in calls}) != len(calls):
        raise Bad("parallel_identical_calls")
    gt = [gt_for_call(by[c["name"]], c["arguments"]) for c in calls]
    return fns, q.strip(), calls, gt


def cmd_parse(a):
    runs = a.runs.split(",")
    resp_by_id, reqs = {}, []
    for run in runs:
        reqs += [json.loads(x) for x in (HERE / "work/nebius" / f"{run}.req.jsonl").read_text().splitlines() if x.strip()]
        rp = HERE / "work/nebius" / f"{run}.resp.jsonl"
        if rp.exists():
            for x in rp.read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    if r.get("status") == 200:
                        resp_by_id[r["req_id"]] = r
    c, why, per_cat = Counter(), Counter(), {}
    cands, seen_q = [], set()
    tok_out = []
    for rq in reqs:
        m = rq["meta"]
        cat = m["category"]
        pc = per_cat.setdefault(cat, Counter())
        pc["slots"] += len(m["slots"])
        r = resp_by_id.get(rq["req_id"])
        if r is None:
            c["requests_missing"] += 1
            pc["slots_no_response"] += len(m["slots"])
            continue
        c["requests_ok"] += 1
        tok_out.append((r.get("usage") or {}).get("completion_tokens") or 0)
        if r.get("finish_reason") not in ("stop", None):
            c[f"finish_{r.get('finish_reason')}"] += 1
        try:
            obj = parse_content(r.get("content"))
            items = obj["items"]
            assert isinstance(items, list)
        except Exception:  # noqa: BLE001
            c["requests_unparsable"] += 1
            pc["slots_unparsable"] += len(m["slots"])
            continue
        if len(items) != len(m["slots"]):
            c["requests_wrong_item_count"] += 1
        for k, slot in enumerate(m["slots"]):
            if k >= len(items):
                pc["slots_missing_item"] += 1
                continue
            raw = items[k]
            pc["items_returned"] += 1
            try:
                fns, q, calls, gt = validate(cat, slot, raw)
            except Bad as e:
                key = str(e).split(":")[0]
                why[f"{cat}:{key}"] += 1
                pc[f"drop_{key}"] += 1
                continue
            except Exception as e:  # noqa: BLE001
                why[f"{cat}:exception:{type(e).__name__}"] += 1
                pc["drop_exception"] += 1
                continue
            qk = re.sub(r"\s+", " ", q.lower())
            if qk in seen_q:
                pc["drop_dup_query"] += 1
                continue
            seen_q.add(qk)
            iid = f"tf_{len(cands):05d}"
            rng = random.Random(f"{SEED}:{rq['req_id']}:{k}")
            hint, style = rng.random() < 0.5, ("openai" if rng.random() < 0.3 else "bfcl")
            shown = copy.deepcopy(fns)
            if hint:
                for f in shown:
                    f["description"] = f["description"] + PY_HINT
            if style == "openai":
                shown = [to_openai(f) for f in shown]
            it = {"id": iid, "category": cat, "messages": [{"role": "user", "content": q}], "functions": shown, "functions_check": fns,
                  "ground_truth": gt, "intended": calls, "python_hint": hint, "schema_style": style,
                  "gen": {"req_id": rq["req_id"], "slot": k + 1, "domain": m["domain"], "subtopic": m["subtopics"][k], "spec": slot,
                          "why_no_call": raw.get("why_no_call") if cat == "irrelevance" else None}}
            # self-check: the intended answer must score correct under the ported BFCL checker
            fake = render_calls(calls) if calls else "None of the provided functions can help with this request."
            sc = bfcl_ast.score_item({"category": cat, "functions": fns, "ground_truth": gt}, fake)
            if not sc["correct"]:
                pc[f"drop_selfcheck_{sc['error_type']}"] += 1
                continue
            if cat == "irrelevance":
                it.pop("ground_truth")
            cands.append(it)
            pc["kept"] += 1
    out = HERE / "work/candidates_raw.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cands))
    kept = Counter(x["category"] for x in cands)
    rep = {"tool": "assay_lab/v3/tooluse_fix/gen_prompts.py", "tool_sha256": sha(__file__), "date": date(), "runs": runs,
           "bfcl_ast_sha256": sha(ROOT / "assay_lab/regress/tooluse/bfcl_ast.py"),
           "requests": len(reqs), **c, "schema_fixes": dict(FIXES), "completion_tokens_mean": round(sum(tok_out) / max(1, len(tok_out)), 1),
           "kept_by_category": dict(kept), "kept_total": len(cands), "drop_reasons": dict(why.most_common()),
           "per_category": {k: dict(v) for k, v in per_cat.items()},
           "python_hint_share": round(sum(x["python_hint"] for x in cands) / max(1, len(cands)), 3),
           "openai_style_share": round(sum(x["schema_style"] == "openai" for x in cands) / max(1, len(cands)), 3),
           "n_functions_hist": dict(sorted(Counter(len(x["functions"]) for x in cands).items())),
           "n_calls_hist": {k: dict(sorted(Counter(len(x["intended"]) for x in cands if x["category"] == k).items())) for k in kept},
           "domains_used": len({x["gen"]["domain"] for x in cands}), "output": str(out.relative_to(ROOT)), "output_sha256": sha(out)}
    (HERE / "work/PARSE_REPORT.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("requests", "kept_by_category", "kept_total", "completion_tokens_mean")}))
    print(json.dumps(rep["drop_reasons"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--run", required=True)
    b.add_argument("--n-req", type=int, required=True)
    b.add_argument("--offset", type=int, default=0)
    b.add_argument("--cycle-domains", action="store_true")
    b.add_argument("--force", action="store_true")
    b.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    p = sp.add_parser("parse")
    p.add_argument("--runs", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "parse": cmd_parse}[a.cmd](a)
