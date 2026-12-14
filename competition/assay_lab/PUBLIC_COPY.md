# Reproducing this copy

This snapshot descends directly from Halo’s competition base. Development histories are retained privately. Historical runs, negative findings and the release comparison have separate labels. A date in an archived note does not certify when the organizers first saw it.

## Recommended path

Use the [training recipe and evaluator](README.md), the [result checks](results/README.md) and the [overlap audit](results/overlap/README.md). The working dataset rebuilders are [rebuild_clean.py](pipeline/v3/rebuild_clean.py) and [rebuild_sources.py](pipeline/v3/rebuild_sources.py). The historical portable archive documents older candidates and an earlier source inventory. It is unnecessary for the current reconstruction outside the exact files identified in [the replay record](results/overlap/replay.json).

The portable copy resolves one historical machine path relative to its source file and updates its single dependent checksum. The short builder pins the resulting 21-file digest. The longer builder first pins the unchanged recipe, verifies the exact historical names and digests for both affected entries, and requires exact replacement digests for those two entries. All other pins remain effective. Both routes began without a target and reproduced all 13,023 rows of the retained training data byte for byte. The longer route checked 20 public input files.

**Scratch path.** The historical code rejects any output-directory path containing the substring “final”, ignoring case. Use a neutral scratch path such as a fresh directory created by mktemp. The example [source command](pipeline/v3/REBUILD_SOURCES.md) shows the full arguments.

## Historical records

The [copy inventory](public_copy.json) records prior and relocated digests. Historical scripts and logs use a generic path where the source recorded a local account. The path token /workspace/participant denotes the old working directory. Use the current entry points above for a new run. Older hashes continue to refer to the original records. Do not use them to validate relocated copies.

Two draft plans and a restart addendum had a local path or a historical service identifier. The repository includes [the panel draft](pipeline/reading_copies/record-1.md), [the earlier adapter draft](pipeline/reading_copies/record-2.md) and [the restart account](pipeline/reading_copies/record-3.md) as explicitly labelled reading copies. The original records remain private. The historical source survey is marked as preliminary and omits an internal note. Only the [current source list](pipeline/v3/sources_clean.tsv) defines the external inputs to the retained training rebuild.

