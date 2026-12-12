# Smart Marketplace Search and Real-Time Analytics System

A beginner-friendly local prototype for the 26CS5206E Algorithm Engineering for Data Systems project. It provides a Streamlit dashboard, SQLite persistence, product search, inventory/version history, duplicate candidates, event-window analytics, and algorithm experiments.

## Features
- Dashboard KPIs and charts for a seeded 1,000-product catalogue and anonymous demo events.
- Product search with price, category-root, and stock filters.
- Keyword search, deterministic feature-hash vector similarity, hybrid ranking, and a simple reranking boost.
- Catalogue manager: add products and update stock.
- Version history: previous inventory state is stored before an update.
- Near-duplicate candidate review using token-set Jaccard similarity and exact verification.
- Windowed event analytics, exact and approximate visitor counts, and event charts.
- Algorithm lab: linear scan timing, p50/p95 calculations, and local shard/replica simulation.
- SQLite database; no paid APIs, payment processing, real customer data, or production deployment.

## Requirements
- Python 3.10 or newer
- Internet connection only for installing Python packages

## Run on Windows PowerShell
```powershell
cd smart_marketplace_analytics
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## Run on macOS/Linux
```bash
cd smart_marketplace_analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The SQLite database `marketplace.db` and seeded demo data are created automatically on first launch. To reset all demo data, stop the app and delete `marketplace.db`; it will be recreated on the next launch.

## Tests
```bash
python -m unittest discover -s tests -v
```

## GitHub upload
Create an empty repository on GitHub, then run these commands from this folder:
```bash
git init
git add .
git commit -m "Initial smart marketplace analytics project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the remote URL with your own repository URL. Do not commit `marketplace.db`, `.venv`, credentials, or private data.

## Project structure
```text
smart_marketplace_analytics/
├── app.py
├── algorithms.py
├── phase2_algorithms.py
├── phase2_storage.py
├── database.py
├── seed_data.py
├── requirements.txt
├── README.md
├── .gitignore
├── docs/
│   ├── ALGORITHM_TRACES.md
│   ├── MILESTONES.md
│   ├── PHASE2_ARTIFACTS.md
│   └── phase2/
└── tests/
    ├── test_algorithms.py
    ├── test_phase2.py
    └── test_phase2_storage.py
```

## Architecture
Streamlit provides the local user interface and invokes Python application logic. `algorithms.py` contains search, similarity, approximate counting, percentile, scan, and shard simulation methods. `database.py` provides SQLite persistence. `seed_data.py` inserts reproducible sample products and anonymous events.

## Algorithm notes and limitations
- The vector representation is a deterministic feature-hashing baseline, not a trained language model. It is included to demonstrate vector retrieval without external APIs.
- Hybrid ranking combines normalized keyword overlap and cosine similarity; it is a teaching prototype, not a production relevance model.
- Duplicate candidates use Jaccard similarity on token sets. Similarity is a review signal, not proof of duplication.
- Approximate unique counting is a compact HyperLogLog-style sketch; its estimate is less reliable for small cardinalities.
- Event windows are calculated from locally stored timestamped events. Seeded events are synthetic.
- The shard/replica page simulates partition assignment and local copies in one process; it is not a distributed deployment.
- Benchmark timings are local observations and vary by machine, Python version, and system load. Run repeated trials before making performance claims.

## Course evidence
The Phase 1 implementation covers Sessions 1–6. It includes:
- L1: linear scan, correctness oracle, operation count and block-read discussion.
- L2: contiguous catalogue records and profiling discussion; memory-layout comparison is a documented extension.
- L3: dynamic event storage and amortized-analysis exercise (see `docs/ALGORITHM_TRACES.md`).
- L4: fingerprint collision and exact verification discussion (see `docs/ALGORITHM_TRACES.md`).
- L5: before/after profiling workflow and reproducibility notes.
- L6: scan benchmark and model-selection evidence.

The supplied Phase 2 plan for Sessions 7–12 is implemented in the additional workspace described below. Course mapping remains aligned to the supplied session descriptions (Module 2, CO2, the stated COI mappings and BTL 4).

## Screenshots
Run the app and capture the Dashboard, Smart Product Search, Catalogue Manager, Streaming Analytics, and Algorithm Lab pages for your report.


## Phase 2 — Advanced Data Structures (Sessions 7–12)

Phase 2 is integrated as an additional **Phase 2 Lab** navigation page. Existing Phase 1 pages and algorithms remain available. Phase 2 uses a separate module (`phase2_algorithms.py`) and a separate SQLite snapshot table; experimental stock-range changes are not written to the Phase 1 product inventory.

### Sections

| Section | Implementation | Marketplace workload |
|---|---|---|
| 7 | Fenwick tree; lazy range-add/range-sum segment tree | Daily purchase-event counts (available sales-activity proxy) and isolated inventory batch experiments |
| 8 | Path-copying persistent segment tree; SQLite snapshot storage | Historical catalogue stock versions |
| 9 | Suffix array, Kasai LCP, DC3/skew guided trace | Exact description substring search |
| 10 | Suffix automaton with suffix links and clone trace | Repeated substring membership |
| 11 | Heavy-light decomposition; splay-based link-cut forest | Category path aggregates and dynamic link/cut |
| 12 | Mo's algorithm; sorted-block decomposition | Offline distinct view-event queries and threshold counts |

### Run Phase 2

Use the same setup commands as Phase 1:

```powershell
cd smart_marketplace_analytics
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open **Phase 2 Lab** from the sidebar. No additional third-party package is required.

### Tests and evidence

```powershell
python -m unittest discover -s tests -v
python -m py_compile app.py phase2_algorithms.py phase2_storage.py
```

The test suite includes the original Phase 1 tests plus Phase 2 randomized oracle tests, boundary/empty-range cases, overlapping lazy updates, historical-version consistency, suffix/LCP checks, automaton clone checks, HLD/link-cut checks, Mo answers and sorted-block comparisons.

Session evidence templates are in `docs/PHASE2_ARTIFACTS.md` and `docs/phase2/`. Each L07_T07 through L12_T12 artifact includes an input fixture, implementation or guided trace, expected-versus-observed results, and an individual-explanation prompt.

### Important implementation notes

- The suffix-array index uses prefix doubling for the runnable implementation; the interface also presents a DC3/skew guided trace for the course construction exercise.
- Suffix-array and suffix-automaton adapters are built per product document to prevent false cross-description matches.
- Persistent versions are partially persistent: new versions are appended and all old roots remain queryable. SQLite snapshots persist product IDs, stock arrays and full catalogue records across app sessions.
- HLD is for a static topology; use the link-cut forest for dynamic link/cut operations.
- The link-cut demonstration rejects cycle-producing links.
- Mo's algorithm is for a known offline batch, not arbitrary online requests.
- Timings are machine-dependent teaching measurements, not production performance claims.

**Sales-data limitation:** Phase 1 events record event type and product ID, but not order value. Therefore Section 7 currently demonstrates exact purchase-event counts by day, not revenue in INR. A monetary sales total would require adding order amounts to the event/order data model.


## Phase 3 — Probabilistic Data Structures (Sessions 13–18)

Phase 3 is integrated as an additional **Phase 3 Lab** navigation page. It adds a separate module (`phase3_algorithms.py`), a separate test module, and six session evidence records. Phase 1 and Phase 2 implementations are retained; the new code does not alter the product/event schema or write approximate values into authoritative catalogue records.

| Section | Implementation | Marketplace workload |
|---|---|---|
| 13 | Bloom, scalable Bloom, counting Bloom and cuckoo filters | Catalogue ID membership prefilter; exact lookup remains authoritative |
| 14 | HyperLogLog with small-range correction and merge | Approximate distinct visitor estimation |
| 15 | Count-Min Sketch | Approximate search-query point frequencies on a declared nonnegative stream |
| 16 | Centroid t-digest | p50/p95/p99 latency summary with exact quantile comparison |
| 17 | MinHash, LSH and SimHash | Near-duplicate listing candidate generation and exact verification |
| 18 | Misra–Gries and Space-Saving | Bounded-memory heavy-hitter candidate discovery |

### Run Phase 3

Use the same virtual-environment and package installation steps as Phase 1. Open **Phase 3 Lab** from the sidebar. No new third-party dependency is required.

### Tests and evidence

```powershell
python -m unittest discover -s tests -v
python -m py_compile app.py phase3_algorithms.py
```

`tests/test_phase3.py` checks Bloom false-negative/FPR behaviour, scalable growth, counting deletion, cuckoo insertion/deletion, HLL estimation/merge, Count-Min one-sided estimates and update restrictions, t-digest quantiles, MinHash/LSH/SimHash, and heavy-hitter bounds. Session templates are in `docs/PHASE3_ARTIFACTS.md` and `docs/phase3/L13_T13.md` through `L18_T18.md`.

### Data and guarantee notes

- Bloom-family filters are prefilters only. Exact catalogue/database checks decide membership. Standard Bloom filters cannot safely delete; counting filters require valid unsaturated counters; cuckoo filters can have fingerprint false positives.
- HyperLogLog and Count-Min Sketch are approximate summaries. HLL merge requires equal precision. Count-Min's stated additive guarantee assumes nonnegative updates.
- The t-digest implementation is a compact educational centroid digest. Its p50/p95/p99 results are evaluated empirically and must not be presented as a universal strict error bound.
- MinHash estimates Jaccard similarity; LSH creates candidates; SimHash Hamming distance is a separate measure. Candidate pairs require exact verification and review.
- Misra–Gries and Space-Saving are candidate summaries, not replacements for exact top-k when exact counts are available.
- The Phase 1 event schema does not persist search-query text or measured request durations. Therefore the Phase 3 query-frequency and latency labs use explicit deterministic teaching fixtures; visitor and product-view workloads reuse locally stored events where available. The UI labels these sources.
- Approximate data structures are demonstrated in-memory and are not used to mutate the Phase 1/2 database. This keeps earlier workflows and records isolated.
