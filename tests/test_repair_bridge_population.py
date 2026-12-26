import unittest
from itertools import combinations, product

import numpy as np
import rtm_repair_bridge_score as score
import rtm_repair_bridge_verify as verify

policy = score.policy
data = score.data


class TestPopulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = data.report()[1]
        cls.path = policy.paths(cls.a)

    def test_disjoint(self):
        a = self.a
        self.assertEqual(a["train"].shape, (1536,))
        self.assertFalse((a["pair"][:1536] >= 3).any())
        self.assertTrue((a["pair"][1536:] >= 3).all())
        for k in ("source", "context", "query"):
            self.assertLess(a[k][:1536].max(), a[k][1536:].min())

    def test_relabel_permute_and_change(self):
        a = dict(self.a)
        for key in ("source", "context", "receipt", "report"):
            a[key] = a[key][:, ::-1]
        for key in ("source", "context", "query"):
            a[key] = -a[key] + 5
        np.testing.assert_array_equal(policy.paths(a).sum(1), self.path.sum(1))
        x = verify.signals(self.a, (1, -1), True)
        np.testing.assert_array_equal(
            x[:, 1], policy.paths(self.a, True)[1536:].mean(1) * self.a["raw"][1536:]
        )

    def test_counts_use_only_development_labels(self):
        a = self.a
        _, groups = policy.counts(a, self.path)
        self.assertEqual(groups[1].sum(), 1536)
        self.assertEqual(groups[0].sum(), (a["raw"][:1536] == a["train"]).sum())

    def test_independent_audit(self):
        w, trust = score.distribution(self.a, {"paths": self.path})
        self.assertAlmostEqual(w.sum(), 3)
        hist = score.history(self.a)
        law = score.oracle.distribution()
        for h, q, weight in zip(hist, trust, w, strict=True):
            m, p = law[tuple(h)]
            self.assertAlmostEqual(float(p), q)
            self.assertAlmostEqual(float(m) / 2, weight.sum())

    def test_singletons_and_pairs_do_not_leak(self):
        hist = score.history(self.a)
        w, trust = score.distribution(self.a, {"paths": self.path})
        for k in (1, 2):
            for axes in combinations(range(6), k):
                for bits in product((-1, 1), repeat=k):
                    mask = (hist[:, axes] == bits).all(1)
                    self.assertAlmostEqual(
                        np.average(trust[mask], weights=w[mask].sum((1, 2))), 0.5
                    )
