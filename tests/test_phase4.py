import unittest
import numpy as np

from phase4_algorithms import (
    distances, exact_top_k, recall_at_k, ProjectionLSH, PStableLSH,
    KDTree, BallTree, HNSWIndex, IVFPQIndex, VectorSearchService,
    guided_nsg_trace, guided_diskann_trace, dimensionality_benchmark,
)


class Phase4Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2401)
        self.x = rng.normal(size=(120, 8))
        self.q = rng.normal(size=8)

    def test_exact_top_k_and_metric_order(self):
        rows = exact_top_k(self.x, self.q, 7, "euclidean")
        oracle = np.argsort(np.linalg.norm(self.x-self.q, axis=1))[:7].tolist()
        self.assertEqual([r["id"] for r in rows], oracle)
        self.assertAlmostEqual(distances(np.array([[1., 0.]]), np.array([1., 0.]), "cosine")[0], 0.0)

    def test_lsh_candidate_interfaces(self):
        angular = ProjectionLSH(8, bits=8, seed=2).build(self.x)
        euclidean = PStableLSH(8, tables=4, bits=3, seed=3).build(self.x)
        self.assertIsInstance(angular.query(self.q, 5), list)
        self.assertIsInstance(euclidean.query(self.q, 5), list)
        self.assertTrue(all("distance" in r and "id" in r for r in angular.query(self.q, 5)))

    def test_kd_and_ball_tree_are_exact(self):
        truth = exact_top_k(self.x, self.q, 10, "euclidean")
        for tree in (KDTree(leaf_size=8).build(self.x), BallTree(leaf_size=8).build(self.x)):
            found, visited = tree.query(self.q, 10)
            self.assertEqual([r["id"] for r in found], [r["id"] for r in truth])
            self.assertGreater(visited, 0)

    def test_hnsw_recall_with_full_search_effort(self):
        index = HNSWIndex(M=8, ef_construction=40).build(self.x)
        found, examined = index.query(self.q, 10, ef_search=len(self.x))
        truth = exact_top_k(self.x, self.q, 10, "euclidean")
        self.assertGreaterEqual(recall_at_k(found, truth, 10), 0.8)
        self.assertGreater(examined, 0)

    def test_ivfpq_returns_valid_candidates_and_error(self):
        index = IVFPQIndex(n_lists=6, n_subquantizers=2, n_centroids=8, n_probe=6).fit(self.x)
        found, examined = index.query(self.q, 5, n_probe=6)
        self.assertEqual(len(found), 5)
        self.assertEqual(examined, len(self.x))
        self.assertGreater(index.code_bytes, 0)

    def test_service_prefilter_and_postfilter(self):
        records = [
            {"id": 10, "category": "Electronics", "price": 100, "stock": 4},
            {"id": 11, "category": "Fashion", "price": 50, "stock": 0},
            {"id": 12, "category": "Electronics", "price": 150, "stock": 2},
        ]
        vectors = np.array([[1.,0.],[0.9,0.1],[0.8,0.2]])
        service = VectorSearchService(vectors, records, [10,11,12], "cosine")
        pre = service.search(np.array([1.,0.]), k=2, category="Electronics", max_price=200, in_stock=True)
        self.assertEqual([r["id"] for r in pre["results"]], [10,12])
        post = service.search(np.array([1.,0.]), k=2, category="Electronics", max_price=200,
                              in_stock=True, strategy="postfilter", candidate_k=3)
        self.assertEqual([r["id"] for r in post["results"]], [10,12])

    def test_guided_traces_and_dimension_benchmark(self):
        self.assertTrue(guided_nsg_trace())
        self.assertEqual(len(guided_diskann_trace()), 4)
        rows = dimensionality_benchmark(sizes=(20,), dimensions=(4,8), repeats=1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all("distance_cv" in r for r in rows))


if __name__ == "__main__":
    unittest.main()
