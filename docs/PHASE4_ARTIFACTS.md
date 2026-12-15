# Phase 4 — Vector Search and High-Dimensional Similarity (Sessions 19–24)

Phase 4 adds an independent **Phase 4 Lab** and a local vector retrieval module. Existing Phase 1 catalogue/search, Phase 2 advanced structures and Phase 3 probabilistic structures remain intact. Search now renders representative product images using the same category image mapping as the Shop page.

## Session coverage

| Section | Session | Implementation and marketplace evidence |
|---|---|---|
| 19 | Dimensionality and exact vector retrieval | Exhaustive exact top-k reference, deterministic feature-hash vectors, catalogue-size/dimension benchmark, pairwise-distance concentration |
| 20 | Distance metrics and projection hashing | Cosine, Euclidean, dot, Manhattan, Hamming; random-hyperplane angular LSH and p-stable Euclidean LSH; candidate recall |
| 21 | KD trees and ball trees | Exact nearest-neighbour tree queries, pruning/node-visit measurements and low/high-dimensional comparison |
| 22 | Graph indexes and disk-based ANN | Runnable single-layer HNSW-style graph experiment; guided NSG navigation and DiskANN SSD-I/O traces |
| 23 | Inverted files and vector quantization | IVF coarse lists, product quantization, PCA-rotation OPQ-style teaching proxy, residual PQ, recall and reconstruction error |
| 24 | Vector service integration and trade-offs | Structured category/price/stock filters, prefilter versus bounded postfilter, candidate IDs and later hybrid-fusion interface |

## Run

Use the same Windows PowerShell setup as previous phases:

    cd smart_marketplace_analytics
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    streamlit run app.py

Open **Phase 4 Lab** in the sidebar. The Search page's **Product image results** section uses the category image URLs already used by Shop.

## Test and syntax checks

    python -m unittest discover -s tests -v
    python -m py_compile app.py phase4_algorithms.py

The test suite in tests/test_phase4.py checks exact top-k against a NumPy oracle, metric values, LSH interfaces, exact KD/ball-tree results, HNSW graph navigation, IVF-PQ candidate generation, structured pre/postfilter behaviour and guided trace/benchmark outputs.

## Important scope and honest implementation labels

- Text vectors use deterministic signed feature hashing. They are reproducible local vectors, not transformer embeddings and do not establish semantic understanding.
- Exact exhaustive top-k is the ground-truth reference. ANN recall is measured against that reference; user relevance requires separate labelled evaluation.
- Random-hyperplane LSH targets angular similarity. p-stable LSH targets Euclidean distance. Select the family that matches the metric.
- KD and ball trees are exact in this implementation; node visits show pruning. High-dimensional pruning may become ineffective.
- HNSW is a runnable single-layer navigable-graph teaching implementation, not a complete multilayer production implementation.
- NSG and DiskANN are guided traces only. No NSG index build, disk-backed DiskANN index, SSD benchmark, or production graph service is claimed.
- IVF/PQ is a runnable NumPy experiment. The OPQ-labelled option uses an orthogonal PCA rotation as a teaching proxy, not an optimized OPQ training procedure. Residual PQ subtracts the selected coarse centroid before subspace coding.
- Quantizer training uses catalogue vectors; queries are evaluated separately. For formal assessment, reserve a dedicated training split and held-out query set.
- Prefilter applies structured constraints before exact vector ranking. Postfilter ranks a bounded global candidate pool and then filters, which can underfill results for restrictive filters.
- L24 freezes an ID-compatible dense-vector service interface and describes future lexical candidate fusion. BM25 is planned for L32 and RRF for L33; neither is implemented in Phase 4.
- Benchmarks are local and hardware-dependent. Report the measured values and fixture parameters rather than claiming universal speedups.

## Session evidence template

Each session record should include: (1) input fixture and parameter values, (2) code or guided trace, (3) expected versus observed output, (4) screenshot(s), and (5) an individual explanation.

| Artifact | Evidence to capture |
|---|---|
| L19_T19 | Exact top-k IDs and dimension/catalogue-size latency and distance-concentration plots |
| L20_T20 | Five-metric table, normalization explanation, LSH signatures/candidates and recall |
| L21_T21 | Same-query exact/tree IDs, node visits and low/high-dimensional comparison |
| L22_T22 | HNSW settings, recall and visited nodes; separate NSG/DiskANN guided-trace screenshots |
| L23_T23 | IVF list/probe settings, PQ codebook size, recall and reconstruction-error comparison |
| L24_T24 | Filter settings, prefilter/postfilter result counts, candidate budget and index-selection rationale |

## Product image update

The Search page now displays image cards beneath the ranked results table. It calls the same CATEGORY_IMAGES mapping and DEFAULT_IMAGE fallback as Shop. Images are representative category photography; the database does not claim each image is an exact SKU photograph.
