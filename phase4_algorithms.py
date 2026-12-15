"""Phase 4 (Sessions 19-24): vector retrieval and high-dimensional similarity.

All runnable indexes are educational local implementations. Exact search is the
ground-truth oracle. NSG and DiskANN are represented as reproducible guided traces,
not claimed as production implementations.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
import numpy as np


def as_matrix(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("vectors must be a non-empty 2D matrix")
    if not np.isfinite(x).all():
        raise ValueError("vectors must contain finite values")
    return x


def distances(vectors, query, metric="cosine"):
    x = as_matrix(vectors)
    q = np.asarray(query, dtype=np.float64)
    if q.shape != (x.shape[1],):
        raise ValueError("query dimension does not match vector dimension")
    if metric == "euclidean":
        return np.linalg.norm(x - q, axis=1)
    if metric == "manhattan":
        return np.abs(x - q).sum(axis=1)
    if metric == "dot":
        return -(x @ q)  # ascending order means highest dot product first
    if metric == "cosine":
        den = np.linalg.norm(x, axis=1) * np.linalg.norm(q)
        sims = np.divide(x @ q, den, out=np.zeros(len(x)), where=den > 1e-12)
        return 1.0 - sims
    if metric == "hamming":
        return np.count_nonzero(x != q, axis=1).astype(float)
    raise ValueError("metric must be cosine, euclidean, dot, manhattan or hamming")


def exact_top_k(vectors, query, k=10, metric="cosine", ids=None):
    x = as_matrix(vectors)
    if int(k) < 1:
        raise ValueError("k must be positive")
    labels = list(range(len(x))) if ids is None else list(ids)
    if len(labels) != len(x):
        raise ValueError("ids length must equal vector count")
    ds = distances(x, query, metric)
    order = np.argsort(ds, kind="stable")[:min(int(k), len(x))]
    return [{"id": labels[int(i)], "distance": float(ds[i])} for i in order]


def recall_at_k(found, truth, k):
    expected = {r["id"] for r in truth[:k]}
    actual = {r["id"] for r in found[:k]}
    return len(expected & actual) / max(1, len(expected))


def fixed_text_vector(text, dimensions=64):
    """Stable signed feature hashing; intentionally not a trained embedding."""
    import hashlib
    if dimensions < 2:
        raise ValueError("dimensions must be >= 2")
    v = np.zeros(dimensions, dtype=float)
    for token in str(text).lower().split():
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        v[h % dimensions] += 1.0 if (h >> 8) & 1 else -1.0
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def make_text_vectors(texts, dimensions=64):
    return np.vstack([fixed_text_vector(t, dimensions) for t in texts])


def dimensionality_benchmark(seed=19, sizes=(100, 500), dimensions=(8, 32, 128), repeats=5):
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for dim in dimensions:
            x = rng.normal(size=(int(n), int(dim)))
            q = rng.normal(size=int(dim))
            timings = []
            for _ in range(repeats):
                start = time.perf_counter()
                exact_top_k(x, q, 10, "euclidean")
                timings.append((time.perf_counter() - start) * 1000)
            sample = rng.normal(size=(min(n, 100), dim))
            pair = np.linalg.norm(sample[:, None, :] - sample[None, :, :], axis=2)
            upper = pair[np.triu_indices(len(sample), 1)]
            rows.append({
                "catalogue_size": int(n), "dimensions": int(dim),
                "mean_query_ms": float(np.mean(timings)),
                "p95_query_ms": float(np.percentile(timings, 95)),
                "mean_pair_distance": float(np.mean(upper)) if len(upper) else 0.0,
                "distance_cv": float(np.std(upper) / np.mean(upper)) if len(upper) and np.mean(upper) else 0.0,
            })
    return rows


class ProjectionLSH:
    """Random-hyperplane LSH for angular/cosine candidate retrieval."""
    def __init__(self, dimensions, bits=12, seed=20):
        if dimensions < 1 or bits < 1:
            raise ValueError("dimensions and bits must be positive")
        self.planes = np.random.default_rng(seed).normal(size=(bits, dimensions))
    def _signature(self, vector):
        return tuple((self.planes @ np.asarray(vector) >= 0).astype(int))
    def build(self, vectors):
        self.vectors = as_matrix(vectors)
        if self.vectors.shape[1] != self.planes.shape[1]:
            raise ValueError("dimension mismatch")
        self.buckets = {}
        for i, v in enumerate(self.vectors):
            self.buckets.setdefault(self._signature(v), []).append(i)
        return self
    def query(self, vector, k=10):
        key = self._signature(vector)
        candidates = list(self.buckets.get(key, []))
        if not candidates:
            for j in range(len(key)):
                near = key[:j] + (1-key[j],) + key[j+1:]
                candidates.extend(self.buckets.get(near, []))
        candidates = sorted(set(candidates))
        return exact_top_k(self.vectors[candidates], vector, k, "cosine", candidates) if candidates else []


class PStableLSH:
    """p-stable Euclidean LSH using floor((a·x+b)/width)."""
    def __init__(self, dimensions, tables=5, bits=4, width=1.5, seed=21):
        if min(dimensions, tables, bits) < 1 or width <= 0:
            raise ValueError("invalid p-stable parameters")
        rng = np.random.default_rng(seed)
        self.width = float(width)
        self.projections = rng.normal(size=(tables, bits, dimensions))
        self.offsets = rng.uniform(0, width, size=(tables, bits))
    def _signature(self, vector, table):
        return tuple(np.floor((self.projections[table] @ vector + self.offsets[table]) / self.width).astype(int))
    def build(self, vectors):
        self.vectors = as_matrix(vectors)
        if self.vectors.shape[1] != self.projections.shape[2]:
            raise ValueError("dimension mismatch")
        self.buckets = []
        for t in range(len(self.projections)):
            bucket = {}
            for i, v in enumerate(self.vectors):
                bucket.setdefault(self._signature(v, t), []).append(i)
            self.buckets.append(bucket)
        return self
    def query(self, vector, k=10):
        candidates = set()
        for t, bucket in enumerate(self.buckets):
            candidates.update(bucket.get(self._signature(vector, t), []))
        ids = sorted(candidates)
        return exact_top_k(self.vectors[ids], vector, k, "euclidean", ids) if ids else []


@dataclass
class _KDNode:
    indices: np.ndarray
    axis: int = -1
    split: float = 0.0
    left: object = None
    right: object = None


class KDTree:
    def __init__(self, leaf_size=12):
        self.leaf_size = max(1, int(leaf_size))
    def build(self, vectors):
        self.vectors = as_matrix(vectors)
        self.root = self._build(np.arange(len(self.vectors)))
        return self
    def _build(self, ids):
        if len(ids) <= self.leaf_size:
            return _KDNode(ids)
        pts = self.vectors[ids]
        axis = int(np.argmax(np.var(pts, axis=0)))
        order = ids[np.argsort(pts[:, axis], kind="stable")]
        mid = len(order) // 2
        node = _KDNode(ids, axis, float(self.vectors[order[mid], axis]))
        node.left, node.right = self._build(order[:mid]), self._build(order[mid:])
        return node
    def query(self, query, k=10):
        q = np.asarray(query, dtype=float)
        if q.shape != (self.vectors.shape[1],) or k < 1:
            raise ValueError("invalid query or k")
        heap, visited = [], 0
        def visit(node):
            nonlocal visited
            if node is None:
                return
            visited += 1
            if node.axis < 0:
                for idx in node.indices:
                    d = float(np.linalg.norm(self.vectors[idx] - q))
                    if len(heap) < k:
                        heapq.heappush(heap, (-d, int(idx)))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-d, int(idx)))
                return
            first, second = (node.left, node.right) if q[node.axis] <= node.split else (node.right, node.left)
            visit(first)
            worst = -heap[0][0] if len(heap) == k else float("inf")
            if abs(q[node.axis] - node.split) <= worst:
                visit(second)
        visit(self.root)
        rows = [{"id": i, "distance": -d} for d, i in heap]
        return sorted(rows, key=lambda r: r["distance"]), visited


@dataclass
class _BallNode:
    indices: np.ndarray
    center: np.ndarray
    radius: float
    left: object = None
    right: object = None


class BallTree:
    """Euclidean ball tree with triangle-inequality pruning."""
    def __init__(self, leaf_size=12):
        self.leaf_size = max(1, int(leaf_size))
    def build(self, vectors):
        self.vectors = as_matrix(vectors)
        self.root = self._build(np.arange(len(self.vectors)))
        return self
    def _build(self, ids):
        pts = self.vectors[ids]
        center = pts.mean(axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
        node = _BallNode(ids, center, radius)
        if len(ids) <= self.leaf_size:
            return node
        axis = int(np.argmax(np.var(pts, axis=0)))
        order = ids[np.argsort(pts[:, axis], kind="stable")]
        mid = len(order) // 2
        if mid == 0 or mid == len(order):
            return node
        node.left, node.right = self._build(order[:mid]), self._build(order[mid:])
        return node
    def query(self, query, k=10):
        q = np.asarray(query, dtype=float)
        if q.shape != (self.vectors.shape[1],) or k < 1:
            raise ValueError("invalid query or k")
        heap, visited = [], 0
        def visit(node):
            nonlocal visited
            if node is None:
                return
            center_dist = float(np.linalg.norm(q - node.center))
            worst = -heap[0][0] if len(heap) == k else float("inf")
            if center_dist - node.radius > worst:
                return
            visited += 1
            if node.left is None and node.right is None:
                for idx in node.indices:
                    d = float(np.linalg.norm(self.vectors[idx] - q))
                    if len(heap) < k:
                        heapq.heappush(heap, (-d, int(idx)))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-d, int(idx)))
                return
            children = [node.left, node.right]
            children.sort(key=lambda n: np.linalg.norm(q - n.center) if n else float("inf"))
            for child in children:
                visit(child)
        visit(self.root)
        rows = [{"id": i, "distance": -d} for d, i in heap]
        return sorted(rows, key=lambda r: r["distance"]), visited


class HNSWIndex:
    """Compact single-layer navigable small-world graph teaching implementation.

    It exposes ef_search and M-like degree controls; it is not a full multilayer
    production HNSW implementation.
    """
    def __init__(self, M=8, ef_construction=40, seed=22):
        if M < 2 or ef_construction < M:
            raise ValueError("M must be >= 2 and ef_construction >= M")
        self.M, self.ef_construction, self.seed = int(M), int(ef_construction), seed
    def build(self, vectors):
        self.vectors = as_matrix(vectors)
        self.graph = [[] for _ in range(len(self.vectors))]
        for i in range(1, len(self.vectors)):
            ds = np.linalg.norm(self.vectors[:i] - self.vectors[i], axis=1)
            nearest = np.argsort(ds, kind="stable")[:self.M]
            for j in nearest:
                j = int(j)
                self.graph[i].append(j)
                self.graph[j].append(i)
                if len(self.graph[j]) > self.M * 2:
                    ranked = sorted(self.graph[j], key=lambda x: np.linalg.norm(self.vectors[j] - self.vectors[x]))
                    self.graph[j] = ranked[:self.M * 2]
        self.entry = 0
        return self
    def query(self, query, k=10, ef_search=32):
        q = np.asarray(query, dtype=float)
        if q.shape != (self.vectors.shape[1],) or k < 1:
            raise ValueError("invalid query or k")
        ef = max(int(k), int(ef_search))
        visited, frontier = {self.entry}, [(float(np.linalg.norm(self.vectors[self.entry]-q)), self.entry)]
        heapq.heapify(frontier)
        while frontier and len(visited) < min(ef, len(self.vectors)):
            _, current = heapq.heappop(frontier)
            for nxt in self.graph[current]:
                if nxt not in visited:
                    visited.add(nxt)
                    heapq.heappush(frontier, (float(np.linalg.norm(self.vectors[nxt]-q)), nxt))
        ids = sorted(visited)
        rows = exact_top_k(self.vectors[ids], q, k, "euclidean", ids)
        return rows, len(visited)


class IVFPQIndex:
    """Educational IVF + product quantization index with optional OPQ rotation.

    Codebooks are trained only on the vectors passed to fit(); callers should
    pass training vectors, not held-out query vectors.
    """
    def __init__(self, n_lists=8, n_subquantizers=4, n_centroids=16, n_probe=2, seed=23):
        if min(n_lists, n_subquantizers, n_centroids, n_probe) < 1:
            raise ValueError("IVF/PQ parameters must be positive")
        self.n_lists, self.m, self.ks, self.n_probe = map(int, (n_lists, n_subquantizers, n_centroids, n_probe))
        self.seed = seed
    @staticmethod
    def _kmeans(x, k, seed, iterations=15):
        rng = np.random.default_rng(seed)
        centers = x[rng.choice(len(x), size=k, replace=len(x) < k)].copy()
        for _ in range(iterations):
            labels = np.argmin(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
            updated = centers.copy()
            for j in range(k):
                members = x[labels == j]
                if len(members):
                    updated[j] = members.mean(axis=0)
            if np.allclose(updated, centers):
                break
            centers = updated
        return centers
    def fit(self, vectors, opq=False, residual=False):
        x = as_matrix(vectors)
        self.dimension = x.shape[1]
        if self.dimension % self.m:
            raise ValueError("dimension must be divisible by n_subquantizers")
        self.opq, self.residual = bool(opq), bool(residual)
        self.rotation = np.eye(self.dimension)
        if self.opq:
            # PCA rotation as an orthogonal transform (OPQ-style educational proxy).
            _, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
            self.rotation = vt.T
            if self.rotation.shape != (self.dimension, self.dimension):
                self.rotation = np.eye(self.dimension)
        z = x @ self.rotation
        self.coarse = self._kmeans(z, min(self.n_lists, len(z)), self.seed)
        self.assignments = np.argmin(((z[:, None, :] - self.coarse[None, :, :]) ** 2).sum(axis=2), axis=1)
        self.codebooks = []
        self.codes = np.zeros((len(z), self.m), dtype=int)
        self.residuals = z.copy()
        for list_id, center in enumerate(self.coarse):
            ids = np.where(self.assignments == list_id)[0]
            if not len(ids):
                continue
            base = z[ids] - center
            if self.residual:
                self.residuals[ids] = base
            else:
                self.residuals[ids] = z[ids]
        subdim = self.dimension // self.m
        for sub in range(self.m):
            chunk = self.residuals[:, sub*subdim:(sub+1)*subdim]
            book = self._kmeans(chunk, min(self.ks, len(chunk)), self.seed + sub + 1)
            self.codebooks.append(book)
            self.codes[:, sub] = np.argmin(((chunk[:, None, :] - book[None, :, :]) ** 2).sum(axis=2), axis=1)
        self.vectors_original = x.copy()
        self.lists = [np.where(self.assignments == i)[0].tolist() for i in range(len(self.coarse))]
        return self
    def query(self, query, k=10, n_probe=None):
        q = np.asarray(query, dtype=float)
        if q.shape != (self.dimension,):
            raise ValueError("query dimension mismatch")
        probes = min(len(self.coarse), max(1, int(n_probe or self.n_probe)))
        zq = q @ self.rotation
        coarse_order = np.argsort(np.linalg.norm(self.coarse-zq, axis=1))[:probes]
        candidates = sorted({i for lid in coarse_order for i in self.lists[int(lid)]})
        if not candidates:
            return [], 0
        subdim = self.dimension // self.m
        reconstructed = np.zeros((len(candidates), self.dimension))
        for row, idx in enumerate(candidates):
            for sub, book in enumerate(self.codebooks):
                reconstructed[row, sub*subdim:(sub+1)*subdim] = book[self.codes[idx, sub]]
            if self.residual:
                reconstructed[row] += self.coarse[self.assignments[idx]]
        # Compare in rotated space; inverse rotation returns original coordinates.
        approx = reconstructed @ self.rotation.T
        rows = exact_top_k(approx, q, k, "euclidean", candidates)
        return rows, len(candidates)
    @property
    def code_bytes(self):
        return int(self.codes.nbytes + sum(b.nbytes for b in self.codebooks) + self.coarse.nbytes)


class VectorSearchService:
    """Vector retrieval facade with structured prefilter/postfilter semantics."""
    def __init__(self, vectors, records, ids=None, metric="cosine"):
        self.vectors = as_matrix(vectors)
        self.records = list(records)
        self.ids = list(ids) if ids is not None else [r.get("id", i) for i, r in enumerate(self.records)]
        if len(self.records) != len(self.vectors) or len(self.ids) != len(self.vectors):
            raise ValueError("vectors, records and ids must have equal lengths")
        self.metric = metric
    def search(self, query, k=10, category=None, max_price=None, in_stock=False, strategy="prefilter", lexical_candidates=None, candidate_k=None):
        if strategy not in ("prefilter", "postfilter"):
            raise ValueError("strategy must be prefilter or postfilter")
        eligible = []
        for i, record in enumerate(self.records):
            ok = (category is None or record.get("category", "").startswith(category))
            ok = ok and (max_price is None or float(record.get("price", 0)) <= float(max_price))
            ok = ok and (not in_stock or int(record.get("stock", 0)) > 0)
            if ok:
                eligible.append(i)
        if strategy == "prefilter":
            pool = eligible
        else:
            pool = list(range(len(self.vectors)))
        if lexical_candidates is not None:
            allowed = set(lexical_candidates)
            pool = [i for i in pool if self.ids[i] in allowed]
        if not pool:
            return {"results": [], "candidates_examined": 0, "filter_strategy": strategy}
        budget = max(k, int(candidate_k or k * 5)) if strategy == "postfilter" else max(k, 1)
        rows = exact_top_k(self.vectors[pool], query, budget, self.metric, [self.ids[i] for i in pool])
        if strategy == "postfilter":
            allowed = set(eligible)
            rows = [r for r in rows if self.ids.index(r["id"]) in allowed][:k]
        else:
            rows = rows[:k]
        by_id = {self.ids[i]: self.records[i] for i in range(len(self.ids))}
        return {"results": [{**by_id[r["id"]], "distance": r["distance"]} for r in rows],
                "candidates_examined": len(pool), "filter_strategy": strategy,
                "lexical_candidate_count": None if lexical_candidates is None else len(set(lexical_candidates))}


def guided_nsg_trace(candidate_ids=(0, 2, 4, 6), entry=0):
    """Small deterministic NSG navigation trace; pedagogical, not a full NSG builder."""
    graph = {0: [1, 2], 1: [0, 3], 2: [0, 4], 3: [1, 5], 4: [2, 6], 5: [3], 6: [4]}
    visited, frontier, trace = set(), [entry], []
    targets = set(candidate_ids)
    while frontier:
        node = frontier.pop(0)
        if node in visited:
            continue
        visited.add(node)
        trace.append({"visited_node": node, "neighbours": graph.get(node, []),
                      "candidate_hit": node in targets})
        frontier.extend(n for n in graph.get(node, []) if n not in visited)
    return trace


def guided_diskann_trace():
    """Illustrative SSD-backed ANN read trace; no real disk index is opened."""
    return [
        {"step": 1, "operation": "load_entry_points", "location": "RAM", "purpose": "Start graph traversal"},
        {"step": 2, "operation": "read_neighbour_list", "location": "SSD", "purpose": "Expand promising graph nodes"},
        {"step": 3, "operation": "fetch_vector_blocks", "location": "SSD", "purpose": "Evaluate shortlisted candidates"},
        {"step": 4, "operation": "rerank_candidates", "location": "RAM", "purpose": "Return approximate top-k"},
    ]


def benchmark_index(index, vectors, query, k=10, metric="euclidean"):
    start = time.perf_counter()
    if isinstance(index, HNSWIndex):
        found, examined = index.query(query, k=k, ef_search=max(32, k))
    elif isinstance(index, (KDTree, BallTree)):
        found, examined = index.query(query, k=k)
    elif isinstance(index, IVFPQIndex):
        found, examined = index.query(query, k=k)
    else:
        found = index.query(query, k=k)
        examined = len(found)
    elapsed = (time.perf_counter() - start) * 1000
    truth = exact_top_k(vectors, query, k, metric)
    return {"query_ms": elapsed, "candidates_or_nodes_examined": examined,
            "recall_at_k": recall_at_k(found, truth, k), "results": found, "ground_truth": truth}
