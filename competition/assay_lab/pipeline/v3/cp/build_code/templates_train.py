"""TRAIN claim templates for the Cell Painting family = every v4 template (v4 SEEN + v4 HELDOUT, mode A -> replicate, B -> specificity,
C -> activity), each with 3 wordings. These are examined (v4) wordings and are used ONLY for the train split and to fit the learned router.
The rules parser may read these. Placeholders: {T} = threshold as a fraction (0.xx), {Tp} = threshold in percent."""

TRAIN = {
 "replicate": {
  "tr_A0": [
   "This assay is reproducible from plate to plate: when each treatment well is compared with the treatment wells of a replicate plate, its most similar well carries the same perturbation in more than {T} of cases.",
   "Plate-to-plate reproducibility is high in this screen: a treatment well's closest match on a replicate plate is a well with the same perturbation more than {T} of the time.",
   "Comparing replicate plates, the nearest treatment well to any given well has the same perturbation in over {T} of comparisons, so the assay reproduces from plate to plate."
  ],
  "tr_A1": [
   "Results replicate on a second plate: for a treatment well, the best-matching treatment well on another replicate plate has the same perturbation in more than {Tp}% of cases.",
   "The profiles hold up on a second replicate plate, where more than {Tp}% of treatment wells find their top match in a well given the same perturbation.",
   "More than {Tp}% of treatment wells are matched to the same perturbation when their nearest neighbour is sought on a second replicate plate."
  ],
  "tr_A2": [
   "Replicate plates in this experiment agree: top-1 same-perturbation matching between replicate plates exceeds {T}.",
   "Agreement between replicate plates is strong, with top-1 same-perturbation matching above {T}.",
   "Top-1 matching of perturbations between replicate plates is greater than {T}, showing that the replicate plates agree."
  ],
  "tr_A3": [
   "The experiment is reproducible across biological replicates: a well's most similar well on a replicate plate shares its perturbation in more than {T} of cases.",
   "Across biological replicate plates, more than {T} of treatment wells have a nearest neighbour that received the same perturbation.",
   "Biological replicates reproduce the profiles: same-perturbation nearest-neighbour matching between replicate plates is above {T}."
  ],
  "tr_A4": [
   "As stated in our methods summary, replicate plates are interchangeable: for over {Tp}% of treatment wells, the nearest well on a replicate plate has the same perturbation.",
   "Our methods summary reports that replicate plates are interchangeable, with the nearest replicate-plate well carrying the same perturbation for more than {Tp}% of treatment wells.",
   "Replicate plates can be used interchangeably (methods summary): over {Tp}% of treatment wells have a same-perturbation nearest neighbour on a replicate plate."
  ],
  "tr_A7": [
   "In response to the reviewer: the screen is technically reproducible, because a well's best match on a replicate plate has the same perturbation more than {Tp}% of the time.",
   "To address the reviewer's concern, technical reproducibility is high: more than {Tp}% of wells best-match a same-perturbation well on a replicate plate.",
   "Reviewer point answered: more than {Tp}% of wells have their best replicate-plate match in a well with the same perturbation, so the screen is technically reproducible."
  ],
  "tr_A8": [
   "Profiles are consistent across plates: matching each treatment well to the most similar well on a replicate plate gives the correct perturbation in more than {T} of attempts.",
   "Cross-plate consistency is high: more than {T} of attempts to match a treatment well to its most similar replicate-plate well return the correct perturbation.",
   "When treatment wells are matched to their most similar well on a replicate plate, the perturbation is correct in over {T} of attempts, so profiles are consistent across plates."
  ],
  "tr_A9": [
   "Lab notebook: replicate plate looks like the first one; same-perturbation top-1 hit rate between replicate plates is over {T}.",
   "Notebook entry: the replicate plate matches the original, with a same-perturbation top-1 hit rate above {T} between replicate plates.",
   "From the notebook: top-1 hit rate for the same perturbation between replicate plates exceeds {T}; the replicate plate reproduces the first."
  ],
  "tr_AH1": [
   "When we line up two independently seeded copies of this plate, a well's closest counterpart on the other copy received the same treatment in more than {T} of cases, so the screen holds up across plating runs.",
   "Across independently seeded copies of the plate, a well's closest counterpart on the other copy got the same treatment over {T} of the time; the screen holds up across plating runs.",
   "The screen holds up across plating runs: on a second, independently seeded copy of the plate, a well's closest counterpart got the same treatment in over {T} of cases."
  ],
  "tr_AH2": [
   "Sister plates agree: pairing every well with its best-correlated well on a sister plate lands on an identically treated well over {Tp}% of the time.",
   "Pairing each well with the best-correlated well of a sister plate lands on an identically treated well in more than {Tp}% of pairings, so sister plates agree.",
   "Sister plates concur, since a well's best-correlated partner on the sister plate was treated identically for over {Tp}% of wells."
  ],
  "tr_AH3": [
   "QC summary: cross-plate concordance (share of wells whose closest well on the duplicate plate shares the treatment) is above {T}.",
   "QC summary: the duplicate plate is concordant, with more than {T} of wells finding a same-treatment well as their closest well there.",
   "QC: concordance with the duplicate plate, i.e. the share of wells whose closest duplicate-plate well shares the treatment, exceeds {T}."
  ],
  "tr_AH4": [
   "Running the screen twice, on two separate physical plates, gives the same answer: more than {Tp}% of wells pick out an identically treated well as their closest profile on the other plate.",
   "The screen gives the same answer when run on two separate physical plates; over {Tp}% of wells pick an identically treated well as their closest profile on the other one.",
   "Over {Tp}% of wells, profiled on two separate physical plates, pick out an identically treated well as the closest profile on the other plate, so a second run gives the same answer."
  ],
  "tr_AH5": [
   "Grant report: plate-level repeatability of the platform is high; looking up each well's closest-profile well on a duplicate plate returns the same treatment above {Tp}% of the time.",
   "For the grant report: the platform repeats well at plate level, as a well's closest-profile well on a duplicate plate has the same treatment more than {Tp}% of the time.",
   "Grant report: above {Tp}% of look-ups of a well's closest-profile well on a duplicate plate return the same treatment, so plate-level repeatability is high."
  ],
  "tr_AH6": [
   "Two physical copies of the plate tell the same story: for more than {T} of wells, the best-scoring well on the other copy was dosed with the identical treatment.",
   "For over {T} of wells, the best-scoring well on the other physical copy of the plate was dosed identically, so both copies tell the same story.",
   "Both physical copies of the plate tell one story; the best-scoring well on the other copy carries the identical treatment for more than {T} of wells."
  ]
 },
 "specificity": {
  "tr_B0": [
   "Each of these compounds produces its own characteristic morphology: a treated well's most similar other treated well received the same compound in more than {T} of cases.",
   "These compounds each induce a characteristic morphology, so the most similar other treated well shares the compound in over {T} of cases.",
   "In more than {T} of cases a treated well's most similar other treated well received the same compound, showing that each compound has its own characteristic morphology."
  ],
  "tr_B1": [
   "The morphological profiles carry compound identity: top-1 same-compound retrieval among the treated wells is above {T}, reflecting each compound's specific biological effect.",
   "Compound identity is encoded in these profiles, with top-1 same-compound retrieval among treated wells exceeding {T} because each compound has a specific biological effect.",
   "Top-1 retrieval of the same compound among treated wells is above {T}; the profiles encode compound identity through each compound's specific biological effect."
  ],
  "tr_B2": [
   "These compounds are recognisable from morphology alone: matching a treated well to its nearest treated well identifies the compound more than {Tp}% of the time.",
   "Morphology alone is enough to recognise these compounds; nearest-neighbour matching between treated wells identifies the compound in over {Tp}% of wells.",
   "Nearest-neighbour matching between treated wells names the right compound more than {Tp}% of the time, so the compounds are recognisable from morphology alone."
  ],
  "tr_B3": [
   "Each compound leaves a unique morphological fingerprint: in more than {T} of queries, the closest treated well is one exposed to the same compound.",
   "The compounds leave unique morphological fingerprints, since the closest treated well was exposed to the same compound in over {T} of queries.",
   "More than {T} of queries return a closest treated well exposed to the same compound: every compound leaves a unique morphological fingerprint."
  ],
  "tr_B4": [
   "The signal in these profiles is compound-specific biology: same-compound nearest-neighbour matching exceeds {T}.",
   "These profiles capture compound-specific biology, as shown by same-compound nearest-neighbour matching above {T}.",
   "Same-compound nearest-neighbour matching is above {T}, so what the profiles capture is compound-specific biology."
  ],
  "tr_B5": [
   "Our manuscript claims the assay discriminates between compounds: a treated well's top match among other treated wells is the same compound in more than {Tp}% of cases.",
   "The manuscript states that the assay discriminates compounds, with more than {Tp}% of treated wells top-matching a well of the same compound.",
   "More than {Tp}% of treated wells top-match another well of the same compound, which our manuscript takes as evidence that the assay discriminates between compounds."
  ],
  "tr_B6": [
   "Every compound in this set has a distinct phenotypic signature: the most similar treated well shares the compound for over {T} of wells.",
   "The compounds have distinct phenotypic signatures; for over {T} of wells, the most similar treated well shares the compound.",
   "For more than {T} of wells, the most similar treated well shares the compound, so each compound has a distinct phenotypic signature."
  ],
  "tr_B8": [
   "A treated well's compound can be predicted from its profile: its nearest treated neighbour carries the same compound more than {Tp}% of the time.",
   "Profiles predict which compound a well received, with the nearest treated neighbour carrying the same compound in more than {Tp}% of wells.",
   "More than {Tp}% of treated wells have a nearest treated neighbour with the same compound, so the compound can be predicted from the profile."
  ],
  "tr_BH1": [
   "Each drug in this panel imprints a phenotype of its own: a dosed well's closest dosed well was given the identical drug in more than {T} of cases.",
   "Every drug in the panel imprints its own phenotype, since the closest dosed well to a dosed well got the identical drug over {T} of the time.",
   "In over {T} of cases a dosed well's closest dosed well was given the identical drug: each drug in this panel imprints a phenotype of its own."
  ],
  "tr_BH2": [
   "What drives these profiles is the molecule itself: wells given a particular chemical pick another well given that same chemical as their best-correlated partner over {Tp}% of the time.",
   "The molecule itself drives these profiles, with more than {Tp}% of wells choosing a well given the same chemical as their best-correlated partner.",
   "Over {Tp}% of wells have a best-correlated partner that received the same chemical, so the molecule itself is what drives these profiles."
  ],
  "tr_BH3": [
   "Pharmacology, not noise: the agent applied to a well can be inferred from its appearance, because the closest-profile well shares the agent in more than {T} of queries.",
   "The agent applied to a well can be read off its appearance (pharmacology, not noise): its closest-profile well shares the agent in over {T} of queries.",
   "Because a well's closest-profile well shares its agent in more than {T} of queries, the applied agent can be inferred from appearance; this is pharmacology, not noise."
  ],
  "tr_BH4": [
   "Grant report: our imaging readout resolves individual molecules, with a same-agent hit rate for the best-correlated well above {Tp}%.",
   "For the grant report: individual molecules are resolved by the imaging readout, as the best-correlated well carries the same agent in over {Tp}% of wells.",
   "Grant report: a same-agent hit rate above {Tp}% for the best-correlated well shows that the imaging readout resolves individual molecules."
  ],
  "tr_BH5": [
   "Drug-specific biology dominates the readout: more than {T} of the time, the best-scoring partner of a well received the identical drug.",
   "The readout is dominated by drug-specific biology; a well's best-scoring partner received the identical drug over {T} of the time.",
   "More than {T} of the time a well's best-scoring partner got the identical drug, so drug-specific biology dominates the readout."
  ],
  "tr_BH6": [
   "The panel's chemicals are told apart by how the cells look: a well's closest-looking well was exposed to the same chemical for over {Tp}% of wells.",
   "How the cells look tells the panel's chemicals apart; for more than {Tp}% of wells, the closest-looking well was exposed to the same chemical.",
   "For over {Tp}% of wells the closest-looking well saw the same chemical, so the panel's chemicals are told apart by cell appearance."
  ]
 },
 "activity": {
  "tr_C0": [
   "A substantial fraction of these compounds produce a detectable phenotype: more than {Tp}% of compound-treated wells are morphologically distinguishable from DMSO wells.",
   "More than {Tp}% of compound-treated wells are morphologically distinguishable from DMSO wells, so a substantial fraction of the compounds produce a detectable phenotype.",
   "These compounds often produce a detectable phenotype: over {Tp}% of the treated wells can be distinguished morphologically from DMSO wells."
  ],
  "tr_C1": [
   "More than {Tp}% of the treated wells show a morphological change that stands out from the DMSO negative controls.",
   "A morphological change that stands out from the DMSO negative controls is seen in more than {Tp}% of the treated wells.",
   "Over {Tp}% of treated wells stand out morphologically from the DMSO negative-control wells."
  ],
  "tr_C2": [
   "The hit rate of this screen is above {Tp}%: that share of compound-treated wells show a phenotype clearly different from untreated DMSO wells.",
   "This screen has a hit rate above {Tp}%, meaning that share of compound-treated wells look clearly different from untreated DMSO wells.",
   "Above {Tp}% of compound-treated wells look clearly different from untreated DMSO wells, giving this screen a hit rate above {Tp}%."
  ],
  "tr_C3": [
   "Most of the activity is real: over {Tp}% of compound-treated wells are active, i.e. their profiles cannot be mistaken for a DMSO well.",
   "Over {Tp}% of compound-treated wells are active, with profiles that cannot be mistaken for a DMSO well.",
   "More than {Tp}% of the compound-treated wells have profiles that could not be mistaken for a DMSO well, i.e. they are active."
  ],
  "tr_C4": [
   "Our manuscript states that more than {Tp}% of treatments perturb cell morphology detectably relative to vehicle (DMSO) controls.",
   "According to our manuscript, over {Tp}% of treatments detectably perturb cell morphology compared with vehicle (DMSO) controls.",
   "The manuscript reports a detectable morphological perturbation, relative to vehicle (DMSO) controls, in more than {Tp}% of treatments."
  ],
  "tr_C5": [
   "Compared with DMSO-treated cells, more than {Tp}% of the compound-treated wells look abnormal.",
   "More than {Tp}% of the compound-treated wells look abnormal when compared with DMSO-treated cells.",
   "Relative to DMSO-treated cells, an abnormal appearance is seen in over {Tp}% of compound-treated wells."
  ],
  "tr_C7": [
   "The morphological response rate exceeds {Tp}%: that fraction of compound wells shows a response that DMSO wells do not.",
   "A response that DMSO wells do not show is found in more than {Tp}% of compound wells; the morphological response rate exceeds {Tp}%.",
   "More than {Tp}% of compound wells respond morphologically in a way DMSO wells do not."
  ],
  "tr_C8": [
   "Phenotypic effects are common in this compound set: in more than {Tp}% of treated wells the profile departs detectably from that of vehicle-only wells.",
   "In over {Tp}% of treated wells the profile departs detectably from vehicle-only wells, so phenotypic effects are common in this compound set.",
   "This compound set commonly produces phenotypic effects: more than {Tp}% of treated wells depart detectably from vehicle-only wells."
  ],
  "tr_CH1": [
   "Most of this library is bioactive: over {Tp}% of dosed wells sit outside the normal range of the solvent-only control wells.",
   "Over {Tp}% of dosed wells fall outside the normal range of solvent-only control wells, so most of this library is bioactive.",
   "This library is mostly bioactive, with more than {Tp}% of dosed wells lying outside the solvent-only controls' normal range."
  ],
  "tr_CH2": [
   "Grant report: the screen's activity rate tops {Tp}%, i.e. that share of dosed wells score beyond the spread seen among mock-treated wells.",
   "For the grant report: more than {Tp}% of dosed wells score beyond the spread of the mock-treated wells, an activity rate above {Tp}%.",
   "Grant report: an activity rate above {Tp}%, meaning that share of dosed wells score outside the spread among mock-treated wells."
  ],
  "tr_CH3": [
   "Few of these molecules are silent: more than {Tp}% of the wells exposed to them look unlike the solvent-only controls, beyond control-to-control scatter.",
   "More than {Tp}% of wells exposed to these molecules look unlike the solvent-only controls by more than control-to-control scatter; few are silent.",
   "Beyond control-to-control scatter, over {Tp}% of exposed wells look unlike the solvent-only controls, so few of these molecules are silent."
  ],
  "tr_CH4": [
   "QC summary: the share of dosed wells scoring above the carrier-only noise ceiling exceeds {T}.",
   "QC summary: more than {T} of dosed wells score above the noise ceiling of the carrier-only wells.",
   "QC: above {T} of dosed wells clear the carrier-only noise ceiling."
  ],
  "tr_CH5": [
   "Upwards of {Tp}% of treatments shift the cells away from the mock-treated baseline by more than that baseline's own scatter.",
   "More than {Tp}% of treatments move the cells off the mock-treated baseline by more than the baseline's own scatter.",
   "The mock-treated baseline is left behind, by more than its own scatter, in over {Tp}% of treatments."
  ],
  "tr_CH6": [
   "Hit calling flags more than {Tp}% of dosed wells as departing from solvent-only wells by more than the controls vary among themselves.",
   "Over {Tp}% of dosed wells are flagged as hits: they depart from solvent-only wells by more than those controls vary among themselves.",
   "More than {Tp}% of dosed wells are called hits for departing from solvent-only wells beyond the controls' own variation."
  ]
 }
}
