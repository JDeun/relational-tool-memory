import unittest

import numpy as np
import rtm_repair_memodaydory_rivergladejay as j


class TestReset(unittest.TestCase):
    def test_vocabulary(self):
        b, m, _ = j.f.train(161956001, 1)
        typ = j.c.fit(161956001)
        for k in j.a.CASES:
            row = j.trial(161956200 + k, k, (typ, b, m), 128)
            self.assertLess(row["error"], 2e-12)

    def test_impossible(self):
        _b, m, _ = j.f.train(161956002, 1)
        inv = np.tile(np.arange(6), (2, 1))
        x = j.q.Target(np.zeros(2, int), np.zeros(2, int), np.array([3, 0]), False)
        vals = j.d.rows(j.e.kernel(m, 6), x)
        ans, _err, w = j.decide(x, inv, m, vals, np.full(2, 0.9), np.ones(2))
        self.assertEqual(w[0], 0.0)
        np.testing.assert_array_equal(ans["memory"], ans["blind"])

    def test_uniform(self):
        _b, m, _ = j.f.train(161956003, 1)
        inv = np.tile(np.arange(6), (2, 1))
        x = j.q.Target(np.zeros(2, int), np.zeros(2, int), np.zeros(2, int), False)
        vals = j.d.rows(j.e.kernel(m, 6), x)
        _, _, w = j.decide(x, inv, m, vals, np.full(2, 0.8), np.zeros(2))
        self.assertAlmostEqual(w[0], 0.5)
