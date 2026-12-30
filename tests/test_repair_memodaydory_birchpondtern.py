import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_birchpondtern as a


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

    def test_group(self):
        x = np.asarray(list(product((False, True), repeat=6)))
        t = a.columns(x)
        for n in (0, 1, 16, 32, 64):
            for errors in (x[:n, 4], np.zeros(n, bool), np.ones(n, bool)):
                np.testing.assert_allclose(
                    a.restore(t[:n], errors, t),
                    a.mixture(t[:n], errors, t, 0.8)[0],
                    atol=2e-14,
                    rtol=0,
                )

    def test_device(self):
        for i in range(4):
            r, t = a.device(230956001 + 100 * i, i, i)
            self.assertEqual(r[4:7], t[4:7])
            for row in (r, t):
                for st, x, _ in row[7]:
                    self.assertTrue(1 <= st[2] <= 41)
                    self.assertLessEqual(st[3], 48)

    def test_variance(self):
        x = np.array([[0, 1], [1, 0]], bool)
        t = np.array([[0, 1], [0, 0], [1, 0], [1, 1]], bool)
        y = np.array([0, 1], bool)
        w = a.mixture(x, y, t, 0.8)[1]
        actual = a.restore(x, y, t, True)
        np.testing.assert_allclose(
            actual, np.array([0, 1, 0, 1]) * w / 36, atol=1.0e-14
        )
        np.testing.assert_array_equal(
            a.balance(np.arange(4), np.array([1, 1, 0, 1], bool)), [2, 0, 1, 3]
        )

    def test_no_lookahead(self):
        x = np.array(list(product((False, True), repeat=6)))
        t = a.columns(x)
        y = np.ones(len(t), int)
        y[::7] = 0
        clean = np.where(x[:, 3], y, -y)
        for m in range(5):
            args = t, x, y, np.arange(16), np.arange(16, 64)
            z, _v = a.select(*args, clean, m, 32)
            alt = -clean
            alt[z] = clean[z]
            np.testing.assert_array_equal(a.select(*args, alt, m, 32)[0], z)
            self.assertEqual(len(set(z)), 32)

    def test_exact(self):
        x = np.array(list(product((False, True), repeat=6)))
        t = a.columns(x)
        for step in (1, 3, 5, 21, 100):
            y = np.ones(len(t), int)
            y[::step] = 0
            free = np.arange(16, 64)[::-1]
            ids = a.balanced(t, y, np.arange(16), free, 44)
            target = t[y != 0].sum(0)
            for j in range(16, 44):
                pool = free[~np.isin(free, ids[:j])]
                options = pool[y[pool] != 0]
                v = ids[:j][y[ids[:j]] != 0]
                if not len(options):
                    self.assertEqual(ids[j], pool[0])
                else:
                    diff = (t[v].sum(0) + t[options]) * np.count_nonzero(y) - (
                        len(v) + 1
                    ) * target
                    self.assertEqual(ids[j], options[np.argmin((diff**2).sum(1))])
