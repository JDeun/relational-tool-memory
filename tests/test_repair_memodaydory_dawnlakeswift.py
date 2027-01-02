import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_dawnlakeswift as a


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
            r, t = a.device(225956001 + 100 * i, i, i, np.zeros((2, 2, 2), bool))
            self.assertEqual(r[4:7], t[4:7])
            for row in (r, t):
                for st, x, _ in row[7]:
                    self.assertEqual(x[0], x[5])
                    self.assertEqual(st[4], int(st[1] > 2))
                    self.assertLessEqual(st[5], 21)

    def test_policy(self):
        rows = a.batch(225956002)
        self.assertEqual(len(rows), 64)
        for row in rows:
            for st, q, _ in row[7]:
                self.assertEqual(q[0], q[1 if st[3] else 5])
