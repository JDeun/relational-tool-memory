import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_stonebrookprinia as r

SEED = 244956001


class Learn(unittest.TestCase):
    def test_assign(self):
        score = np.array([[10, 10, 10], [9, 8, 0], [8, 0, 0]])
        np.testing.assert_array_equal(r.coverage(score), [2, 1, 0])
        for n in range(6):
            for values in (score[:, np.arange(n) % 3], np.zeros((3, n))):
                best = max(
                    sum(values[a, i] for i, a in enumerate(p))
                    for p in product(range(3), repeat=n)
                    if len(set(p)) == min(n, 3)
                )
                self.assertEqual(r.dynamic(values), best)
                y = r.coverage(values)
                self.assertEqual(sum(values[a, i] for i, a in enumerate(y)), best)

    def test_utility(self):
        hist = np.zeros((5, 10))
        x = np.log1p(np.arange(50).reshape(5, 10) / 100)
        obs = np.stack([x, -x, x * 0 + 0.1])
        future = x * 0.4
        out = r.utility(hist, obs, future)
        self.assertAlmostEqual(out[2], 0.0)
        for j in range(3):
            base = hist + np.delete(obs, j, axis=0).sum(0)
            p = r.distribution(base, "memory")
            z = np.exp(obs[j])
            t = np.exp(future)
            ref = np.log((p * z * t).sum() / ((p * z).sum() * (p * t).sum()))
            self.assertAlmostEqual(out[j], ref)
        np.testing.assert_allclose(r.utility(hist, obs, hist), 0.0, atol=1e-14)

    def test_development(self):
        model = r.a.unpack(r.a.train(SEED)["params"])
        b, report, _ = r.develop(SEED, model)
        self.assertGreater(report[-1][1], 0)
        self.assertLessEqual(report[3], report[2])
        for k in (0, 1):
            row = r.trial(SEED + 100 * k, k, 64, (*model, b))
            self.assertEqual(row["decisions"]["direct"][1:], [0, 0])
