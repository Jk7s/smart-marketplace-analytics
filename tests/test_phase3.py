import unittest, random
from phase3_algorithms import (
    BloomFilter, ScalableBloomFilter, CountingBloomFilter, CuckooFilter,
    HyperLogLog, CountMinSketch, TDigest, MinHash, LSH, shingles, jaccard,
    simhash, hamming_distance, MisraGries, SpaceSaving, exact_frequencies
)

class Phase3Tests(unittest.TestCase):
    def test_bloom_no_false_negatives_and_measured_fpr(self):
        bf=BloomFilter(500,0.01)
        inserted=[f"id-{i}" for i in range(500)]
        for x in inserted: bf.add(x)
        self.assertTrue(all(x in bf for x in inserted))
        absent=[f"absent-{i}" for i in range(5000)]
        observed=bf.observed_fpr(absent)
        self.assertLess(observed,0.04)
        self.assertGreaterEqual(bf.memory_bytes,1)
        self.assertGreater(bf.hash_count,0)
    def test_scalable_bloom_growth(self):
        sb=ScalableBloomFilter(10,0.02)
        values=[f"x{i}" for i in range(55)]
        for x in values: sb.add(x)
        self.assertGreater(len(sb.filters),1)
        self.assertTrue(all(x in sb for x in values))
    def test_counting_bloom_valid_deletion(self):
        cb=CountingBloomFilter(100,0.01)
        cb.add("a"); cb.add("b")
        self.assertIn("a",cb); self.assertTrue(cb.remove("a"))
        self.assertNotIn("a",cb); self.assertIn("b",cb)
        self.assertFalse(cb.remove("never-added"))
    def test_cuckoo_insert_membership_and_delete(self):
        cf=CuckooFilter(64,seed=19)
        inserted=[f"sku-{i}" for i in range(40)]
        successes=[x for x in inserted if cf.add(x)]
        self.assertGreaterEqual(len(successes),35)
        self.assertTrue(all(x in cf for x in successes))
        trace_filter=CuckooFilter(8,bucket_size=1,seed=0)
        for i in range(6): trace_filter.add(f"trace-{i}")
        self.assertTrue(any(row["operation"] == "relocate" for row in trace_filter.trace))
        target=successes[0]
        self.assertTrue(cf.remove(target)); self.assertNotIn(target,cf)
    def test_hll_estimate_and_merge(self):
        values=[f"user-{i%700}" for i in range(5000)]
        h=HyperLogLog(10); h.update(values)
        self.assertLess(abs(h.estimate()-700)/700,0.15)
        for seed in (22,23,24,25):
            trial=HyperLogLog(10,seed=seed); trial.update(values)
            self.assertLess(abs(trial.estimate()-700)/700,0.15)
        a=HyperLogLog(10); b=HyperLogLog(10)
        a.update(values[::2]); b.update(values[1::2]); a.merge(b)
        self.assertAlmostEqual(a.estimate(),h.estimate(),places=8)
        with self.assertRaises(ValueError): a.merge(HyperLogLog(9))
        with self.assertRaises(ValueError): a.merge(HyperLogLog(10,seed=22))
    def test_cms_one_sided_and_nonnegative(self):
        values=["a"]*100+["b"]*30+["c"]*5
        cms=CountMinSketch(0.05,0.01)
        for x in values: cms.add(x)
        exact=exact_frequencies(values)
        for x,n in exact.items(): self.assertGreaterEqual(cms.estimate(x),n)
        with self.assertRaises(ValueError): cms.add("a",-1)
        self.assertGreater(cms.width,0); self.assertGreater(cms.depth,0)
    def test_tdigest_quantiles_reasonable(self):
        rng=random.Random(16)
        values=[rng.lognormvariate(3,0.7) for _ in range(4000)]
        td=TDigest(120); td.batch_update(values)
        ordered=sorted(values)
        for q in (0.5,0.95,0.99):
            exact=ordered[round(q*(len(ordered)-1))]
            approx=td.quantile(q)
            self.assertLess(abs(approx-exact)/max(1,exact),0.25)
        self.assertLess(len(td.centroids),len(values))
    def test_minhash_lsh_and_simhash(self):
        a=shingles("wireless bluetooth noise cancelling headphones",2)
        b=shingles("wireless bluetooth noise cancelling headphone",2)
        self.assertGreater(jaccard(a,b),0.4)
        mh=MinHash(64); sa,sb=mh.signature(a),mh.signature(b)
        self.assertGreater(mh.similarity(sa,sb),0.35)
        pairs=LSH(16,4).candidates({"a":sa,"b":sb})
        self.assertIsInstance(pairs,list)
        self.assertLess(hamming_distance(simhash("hello world"),simhash("hello world")),1)
    def test_heavy_hitters_candidates_and_bounds(self):
        stream=["a"]*100+["b"]*60+["c"]*30+["d"]*10+["e"]*5
        mg=MisraGries(5); mg.update_all(stream)
        ss=SpaceSaving(3); ss.update_all(stream)
        self.assertIn("a",mg.counters); self.assertIn("b",mg.counters)
        self.assertLessEqual(len(mg.counters),4)
        self.assertLessEqual(len(ss.counters),3)
        self.assertIn("a",ss.counters)
        self.assertEqual(exact_frequencies(stream)["a"],100)

if __name__=="__main__": unittest.main()
