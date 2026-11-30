import random
import unittest
from phase2_algorithms import (
    FenwickTree, LazySegmentTree, PersistentSegmentTree,
    suffix_array, lcp_array, SuffixArrayIndex, SuffixAutomaton,
    HeavyLightDecomposition, LinkCutTree, mo_range_distinct,
    SortedBlockCounter, naive_range_sum, naive_distinct,
    dc3_guided_trace, benchmark_range_structures, naive_tree_path_sum
)


class Phase2Tests(unittest.TestCase):
    def test_fenwick_randomized_oracle_and_boundaries(self):
        rng = random.Random(17)
        a = [rng.randint(-5, 20) for _ in range(40)]
        bit = FenwickTree(a)
        self.assertEqual(bit.range_sum(1, 40), sum(a))
        self.assertEqual(bit.range_sum(1, 1), a[0])
        self.assertEqual(bit.range_sum(41, 40), 0)
        for _ in range(100):
            if rng.random() < .45:
                i, d = rng.randint(1, len(a)), rng.randint(-5, 5)
                a[i-1] += d
                bit.add(i, d)
            else:
                l, r = sorted([rng.randint(1, len(a)), rng.randint(1, len(a))])
                self.assertEqual(bit.range_sum(l, r), sum(a[l-1:r]))

    def test_lazy_segment_tree_randomized_overlapping_updates(self):
        rng = random.Random(23)
        a = [rng.randint(0, 15) for _ in range(31)]
        seg = LazySegmentTree(a)
        self.assertEqual(seg.range_sum(0, 30), sum(a))
        self.assertEqual(seg.range_sum(7, 6), 0)
        updates = [(0, 30, 2), (4, 18, 3), (12, 25, -1), (9, 9, 7)]
        for l, r, d in updates:
            seg.range_add(l, r, d)
            for i in range(l, r+1): a[i] += d
            self.assertEqual(seg.range_sum(0, 30), sum(a))
        for _ in range(100):
            l, r = sorted([rng.randrange(len(a)), rng.randrange(len(a))])
            self.assertEqual(seg.range_sum(l, r), sum(a[l:r+1]))

    def test_persistent_versions_do_not_mutate_earlier_roots(self):
        p = PersistentSegmentTree([2, 4, 6, 8])
        v1 = p.update(0, 1, 40)
        v2 = p.update(v1, 3, 80)
        self.assertEqual(p.range_sum(0, 0, 3), 20)
        self.assertEqual(p.range_sum(v1, 0, 3), 56)
        self.assertEqual(p.range_sum(v2, 0, 3), 128)
        self.assertEqual(p.range_sum(0, 1, 2), 10)
        self.assertEqual(p.version_count, 3)

    def test_suffix_array_lcp_and_document_boundaries(self):
        s = "banana"
        sa = suffix_array(s)
        self.assertEqual([s[i:] for i in sa], sorted(s[i:] for i in range(len(s))))
        self.assertEqual(lcp_array(s, sa), [0, 1, 3, 0, 0, 2])
        idx = SuffixArrayIndex({"a": "market", "b": "place"})
        self.assertTrue(idx.contains("ket"))
        self.assertFalse(idx.contains("t p"))
        self.assertFalse(idx.contains("xyz"))
        self.assertEqual(idx.matching_documents("ace"), ["b"])

    def test_suffix_automaton_membership_and_clone_case(self):
        sam = SuffixAutomaton("abcbc")
        for q in ["a", "ab", "bc", "cbc", "bcb"]:
            self.assertTrue(sam.contains(q), q)
        for q in ["ac", "bb", "cbcb", "xyz"]:
            self.assertFalse(sam.contains(q), q)
        self.assertGreater(sam.state_count, 1)
        self.assertTrue(any(row["clone_created"] is not None for row in sam.trace))

    def test_dc3_guided_trace_and_range_benchmark(self):
        trace = dc3_guided_trace("banana")
        self.assertTrue(trace["sample_triples"])
        self.assertTrue(trace["mod0_order"])
        self.assertIn("Merge", trace["merge_rule"])
        result = benchmark_range_structures(size=100, query_count=30, seed=4)
        self.assertTrue(result["all_results_match"])

    def test_hld_matches_naive_tree_paths(self):
        # 0--1--3,  |  \--4
        #  \--2--5
        adj = {0:[1,2], 1:[0,3,4], 2:[0,5], 3:[1], 4:[1], 5:[2]}
        vals = [1,2,3,4,5,6]
        hld = HeavyLightDecomposition(adj, vals, 0)
        self.assertEqual(hld.path_sum(3, 5), 4+2+1+3+6)
        self.assertEqual(hld.path_sum(3, 4), 4+2+5)
        self.assertEqual(hld.path_sum(3, 5), naive_tree_path_sum(adj, vals, 3, 5))

    def test_link_cut_tree_link_cut_and_cycle_rejection(self):
        lct = LinkCutTree([1,2,3,4])
        self.assertTrue(lct.link(0,1))
        self.assertTrue(lct.link(1,2))
        self.assertFalse(lct.link(0,2))  # would create a cycle
        self.assertEqual(lct.path_sum(0,2), 6)
        self.assertTrue(lct.cut(1,2))
        with self.assertRaises(ValueError):
            lct.path_sum(0,2)
        self.assertTrue(lct.link(2,3))
        self.assertEqual(lct.path_sum(2,3), 7)

    def test_mo_answers_match_naive_and_reports_movement(self):
        a = [1,2,1,3,2,4,3,3,5]
        qs = [(0,4),(2,7),(0,8),(4,4),(7,6)]
        got, moves = mo_range_distinct(a, qs)
        expected = [naive_distinct(a,l,r) for l,r in qs]
        self.assertEqual(got, expected)
        self.assertGreaterEqual(moves, 0)

    def test_sorted_block_count_matches_naive(self):
        a = [8,1,5,2,9,3,3,7,4,6,2]
        idx = SortedBlockCounter(a)
        for l in range(len(a)):
            for r in range(l, len(a)):
                for t in [2,5,8]:
                    self.assertEqual(idx.count_leq(l,r,t),
                                     sum(x <= t for x in a[l:r+1]))
        self.assertEqual(idx.count_leq(5,4,3), 0)
        count, trace = idx.trace_count_leq(1, 9, 5)
        self.assertEqual(count, sum(x <= 5 for x in a[1:10]))
        self.assertTrue(trace)


if __name__ == "__main__":
    unittest.main()
