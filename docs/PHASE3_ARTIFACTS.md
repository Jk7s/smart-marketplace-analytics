# Phase 3 artifacts — Sessions 13–18

Each session artifact records its input fixture, implementation or guided trace, expected-versus-observed evidence, limitations/guarantees, and an individual explanation prompt.

| Session | Artifact | Evidence |
|---|---|---|
| 13 | `phase3/L13_T13.md` | Bloom FPR/memory, scalable growth, valid deletion and cuckoo relocation/deletion |
| 14 | `phase3/L14_T14.md` | HLL relative error, register memory, small-cardinality correction and merge |
| 15 | `phase3/L15_T15.md` | Count-Min width/depth, frequency error and nonnegative-update guarantee |
| 16 | `phase3/L16_T16.md` | Exact versus digest p50/p95/p99, compression and centroid memory |
| 17 | `phase3/L17_T17.md` | Exact Jaccard, MinHash estimate, LSH candidate precision/recall and SimHash distance |
| 18 | `phase3/L18_T18.md` | Misra–Gries/Space-Saving candidates, exact top-k and counter guarantees |

## Reproducibility

Run `python -m unittest discover -s tests -v`. Fixtures use deterministic strings/seeds where randomness is involved. Record the Python version and machine when reporting timings or memory estimates. The UI exposes parameter changes and exact oracles alongside approximate results.

## Required classroom rhythm

For each 50-minute lecture and tutorial: 5 minutes recall, 15 minutes concept/design, 20 minutes activity, 5 minutes checking, and 5 minutes individual response. Extended experiments are completed after class.
