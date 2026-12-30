import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_elmhavenjay as a


class Patterns(unittest.TestCase):
    def test_rank(self):
        x = np.asarray(list(product((False, True), repeat=6)))
        for idx, expected in [(x, 41), (x[x[:, 0]], 25), (x[:1], 0)]:
            raw, keys = a.candidates(idx)
            self.assertEqual(len(keys), expected)
            q = raw ^ raw[:1]
            for v in q.T:
                self.assertTrue(
                    not v.any() or np.any(np.all(q[:, keys] == v[:, None], axis=0))
                )

    def test_invariance(self):
        x = np.asarray(list(product((False, True), repeat=6)))
        raw, ids = a.candidates(x)
        mask = raw[:, ids]
        for err in (np.zeros(32, bool), x[:32, 3], np.ones(32, bool)):
            p, t = a.mixture(mask[:32], err, mask[32:], 0.8)
            r, z = a.mixture(~mask[:32], err, ~mask[32:], 0.8)
            np.testing.assert_allclose(p, r, atol=1e-14, rtol=0)
            self.assertAlmostEqual(t, z)
            flat = np.zeros((32, 0), bool)
            result, mass = a.mixture(flat, err, flat, 0.8)
            self.assertEqual(mass, 0)
            np.testing.assert_allclose(result, a.predict(x[:32], err, x[32:])[0][2])

    def test_device(self):
        for i in range(4):
            r = a.device(224956001 + 100 * i, i, i)
            self.assertEqual(len(r[4]), i)
            self.assertGreaterEqual(r[5], r[6])
            self.assertEqual(r[7][0][0][2], r[7][1][0][2])
