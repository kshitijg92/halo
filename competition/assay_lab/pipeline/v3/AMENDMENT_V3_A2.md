# V3 pre-registration amendment A2 (coordinator; written before any V3 or reference job was launched)

This amends `AMENDMENT_V3_A1.md` (sha256 de0c19de98e8be9983af6c93725a52c21e38a2ba14a4834b997ea3ffe8635527), §A1.3, first bullet. Nothing has been launched yet, and no V3, open-set or reference result exists.

**Change: the reference job runs `train/spec_v3_open_refs_min.json` now.** That job is base plus JM s20261202, about $11. The JM s20261203 and s20261204 open-set references come later, from a spec built from steps 9–16 of `spec_v3_open_refs.json`. Those steps are unchanged and are identical to that spec's per-seed blocks. They run only if the remaining Modal budget allows.

**Why.** The ship rule (§5 rule 2, plus A1.1) uses only JM s20261202. The s03/s04 rows are descriptive. Claude's Modal lanes stand at about $47 of the $120 cap. The full reference job would leave about $29, too little for V3 seeds 2–3 and the final run. Deferring s03/s04 changes no ship decision; it only reorders spend.

**Reporting.** If s03/s04 never run, the writeup says so. The V3 − JM comparison then rests on one JM seed, with JM's 3-seed spread from the existing dev sets reported alongside.
