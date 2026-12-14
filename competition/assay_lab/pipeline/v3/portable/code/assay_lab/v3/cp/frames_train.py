"""V3 CP train-pool claim frames (W3, agent-code:claude, Dec 4 2026). Short frames only: at most 12 per claim type (D2 ruling).
Written clean-room: the CP dev/final templates, the CP paraphrase files and the dev cases were not opened. Slots: {T} = threshold as a
fraction with 2 decimals, {Tp} = the same threshold in whole percent. Semantics per claim type are in slot_spec.json (= build RULE).
Bulk paraphrases come later from W2 (Nebius); eval-pool wording is not written here."""

NEW = {
    "replicate": [
        "Independent replicate plates reproduce each other: a treatment well's nearest treatment well on a different physical plate has the same perturbation in more than {T} of queries.",
        "Plate-to-plate agreement is above {T} here, measured as how often a well's top match on another physical plate shares its perturbation.",
        "More than {Tp}% of treatment wells retrieve a same-perturbation well as their single best match on a separate physical plate.",
        "Our replicate design works: top-1 retrieval of the matching perturbation across physical plates succeeds for over {Tp}% of wells.",
        "Seeding the layout on a second physical plate changes little; the best cross-plate match of a well carries its perturbation more than {T} of the time.",
        "Methods note: between distinct physical plates, same-perturbation top-1 retrieval is greater than {T}.",
        "Take any treatment well and find its closest treatment well on another physical plate: that well received the same perturbation in over {Tp}% of cases.",
        "The physical replicates line up, with same-perturbation nearest-neighbour retrieval between different plates exceeding {Tp}%.",
        "Supplementary figure caption: cross-plate top-1 matching to the same perturbation is above {T}, so the replicate plates reproduce.",
        "Wells on separate physical plates are concordant: over {T} of wells have a best-matching well on the other plate with the identical perturbation.",
        "Run-to-run reproducibility across different physical plates exceeds {Tp}% by top-1 same-perturbation matching.",
        "Reproducibility check passed: the fraction of wells whose top cross-plate hit shares their perturbation is higher than {T}.",
    ],
    "specificity": [
        "Each perturbation leaves a recognisable morphological signature: a treated well's closest other treated well received the same perturbation in more than {T} of queries.",
        "The profiles identify the compound, with nearest-neighbour retrieval of the same compound among treated wells above {Tp}%.",
        "Compound-specific effects explain these data, since the top match of a treated well shares its compound over {T} of the time.",
        "A well's treatment can be read from its profile alone; its best-matching treated well carries the same treatment for more than {Tp}% of wells.",
        "Lab meeting slide: these compounds separate cleanly by morphology, with same-compound top-1 matching above {T}.",
        "More than {Tp}% of treated wells find a well of the same compound as their most similar treated profile, reflecting compound-specific biology.",
        "The phenotypes are distinct per compound: top-1 same-compound retrieval exceeds {T}.",
        "Morphology discriminates the treatments here; the closest treated well matches the query's treatment in over {T} of cases.",
        "Our compound set is resolvable by Cell Painting: for over {Tp}% of treated wells the nearest treated well received the identical compound.",
        "Draft abstract: each compound produces a specific phenotype, as a treated well's top neighbour shares the compound more than {T} of the time.",
        "Compound identity is recoverable from these profiles at a top-1 rate above {Tp}%.",
        "Same-compound wells cluster together: the most similar treated well to a query comes from the same compound in more than {T} of queries.",
    ],
    "activity": [
        "More than {Tp}% of treated wells differ detectably from the DMSO wells of their plate.",
        "These compounds are often morphologically active: the share of treated wells that separate from the DMSO controls is above {T}.",
        "Over {Tp}% of treatment wells show a profile that the DMSO wells do not reach.",
        "The active-well rate, judged against DMSO negative controls, exceeds {T} in this screen.",
        "Screening summary: above {Tp}% of compound wells are hits against the DMSO background.",
        "Treated wells often look different from vehicle: more than {T} of them are distinguishable from the DMSO wells.",
        "These perturbations often change cell morphology; over {Tp}% of treated wells stand apart from the vehicle (DMSO) controls.",
        "The phenotypic hit rate versus DMSO is greater than {T}.",
        "In more than {Tp}% of compound-treated wells, morphology departs from what the DMSO wells show.",
        "Results section: the fraction of treated wells distinguishable from DMSO exceeds {T}.",
        "Relative to the DMSO wells on the same plate, more than {T} of treated wells are active.",
        "The compounds produce measurable effects in more than {Tp}% of treated wells when compared with DMSO negative controls.",
    ],
}

assert all(len(v) <= 12 for v in NEW.values())
